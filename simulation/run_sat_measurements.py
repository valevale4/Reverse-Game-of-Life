"""Ein Vorgänger pro gehaltenem Testziel: CaDiCaL, Messwerte, Forward-Pruefung.

Ein Hintergrundprozess bleibt fuer mehrere Boards bestehen, erzeugt aber fuer
JEDES Board einen frischen Solver. Bei Timeout wird der Prozess beendet und
neu gestartet. Damit funktioniert ein echtes Zeitlimit auch unter Windows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import platform
import sys
import time
import traceback
import os
import uuid
import faulthandler
import threading
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED, CancelledError
import importlib.metadata

import numpy as np
from experiment_data import (discover, load_split, stratified_indices, file_sha256,
                             save_json, CONDITIONS, board_id)

DEFAULT_SOLVER = 'cadical300'
# Exakt die zuvor ausgelieferte Version: Resume mit einem Worker bleibt moeglich.
LEGACY_SINGLE_WORKER_SHA256 = '332eb2cd0bfed5f8ba21156c619094cb9948700a4c6e1546ea087c88fa03e14e'
PRE_REORGANIZATION_SHA256 = 'd13eab60e3333cfe41a907874dadff12ea93b2ad4a08c6f921bbbc0379de9723'
LEGACY_PARALLEL_SHA256 = '86bfa3baa5c4b01544305b4110cef9d242be87f11061c930cc695e893191f343'


def solver_worker(connection, solver_name, log_path=None):
    """Imports/Prozessstart vor Messung; Encoding und Solver innerhalb Messung."""
    log_handle = None
    if log_path is not None:
        log_handle = open(log_path, 'a', encoding='utf-8', buffering=1)
        # Native Solver-Abbrueche schreiben oft direkt auf stderr (Dateideskriptor 2).
        os.dup2(log_handle.fileno(), 2)
        faulthandler.enable(file=log_handle, all_threads=True)
        print(f'Worker PID={os.getpid()} solver={solver_name}', file=log_handle, flush=True)
    try:
        from pysat.solvers import Solver
        from gol.sat_encoding import encode_predecessor, decode_model
        from gol.core import step
        # Verfuegbarkeit pruefen, aber dieser Solver bearbeitet KEIN Ziel.
        with Solver(name=solver_name):
            pass
        connection.send({'kind': 'ready'})
    except BaseException:
        connection.send({'kind': 'startup_error', 'error': traceback.format_exc()})
        connection.close()
        return
    try:
        while True:
            task = connection.recv()
            if task is None:
                break
            target = np.asarray(task['target'], dtype=np.uint8)
            boundary = CONDITIONS[task['condition']]
            if log_handle is not None:
                print(f"CASE {board_id(target)} condition={task['condition']}", file=log_handle, flush=True)
            solver = None
            values = {'encoding_seconds': None, 'solver_setup_seconds': None,
                      'solver_seconds': None, 'validation_seconds': None,
                      'n_variables': int(target.size), 'n_clauses': None}
            started = time.perf_counter()
            connection.send({'kind': 'started', 'phase': 'encoding'})
            try:
                before = time.perf_counter()
                cnf = encode_predecessor(target, boundary)
                values['encoding_seconds'] = time.perf_counter() - before
                values['n_clauses'] = len(cnf.clauses)
                connection.send({'kind': 'progress', 'phase': 'solver_setup', **values})
                before = time.perf_counter()
                solver = Solver(name=solver_name)
                # Vorhandene Encoding-Funktion wiederverwenden; [] sicher behandeln.
                for clause in cnf.clauses:
                    solver.add_clause(clause)
                values['solver_setup_seconds'] = time.perf_counter() - before
                connection.send({'kind': 'progress', 'phase': 'solving', **values})
                before = time.perf_counter()
                raw = solver.solve()
                values['solver_seconds'] = time.perf_counter() - before
                values['solver_statistics'] = solver.accum_stats()
                connection.send({'kind': 'progress', 'phase': 'validation', **values})
                before = time.perf_counter()
                predecessor = decode_model(solver.get_model(), len(target)) if raw is True else None
                validated = bool(np.array_equal(step(predecessor, boundary), target)) if raw is True else None
                if raw is True and not validated:
                    raise RuntimeError('Forward(Vorgaenger) != Ziel!')
                values['validation_seconds'] = time.perf_counter() - before
                status = 'SAT' if raw is True else 'UNSAT' if raw is False else 'UNKNOWN'
                solver.delete()
                solver = None
                values.update(status=status, forward_validated=validated,
                              predecessor=predecessor.tolist() if predecessor is not None else None,
                              total_seconds=time.perf_counter() - started,
                              measurement_complete=True, timeout=False, timeout_phase=None)
                connection.send({'kind': 'done', **values})
            except BaseException:
                if solver is not None:
                    solver.delete()
                connection.send({'kind': 'done', **values, 'status': 'ERROR',
                                 'error': traceback.format_exc(), 'error_kind': 'python_exception', 'measurement_complete': False,
                                 'total_seconds': time.perf_counter()-started, 'timeout': False,
                                 'forward_validated': False, 'predecessor': None})
    except (EOFError, BrokenPipeError):
        pass
    finally:
        connection.close()
        if log_handle is not None:
            faulthandler.disable()
            log_handle.close()


class TimedWorker:
    def __init__(self, solver_name, diagnostic_dir=None):
        self.solver_name = solver_name
        self.diagnostic_dir = Path(diagnostic_dir).resolve() if diagnostic_dir is not None else None
        self.log_path = None
        self.process = None
        self.connection = None

    def close(self, force=False):
        if self.process is not None:
            if force:
                if self.process.is_alive():
                    self.process.terminate()
            else:
                try:
                    self.connection.send(None)
                except (OSError, EOFError, BrokenPipeError):
                    pass
            self.process.join(timeout=2)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=2)
            self.connection.close()
            self.process = self.connection = None

    def start(self):
        parent, child = mp.get_context('spawn').Pipe()
        if self.diagnostic_dir is not None:
            self.diagnostic_dir.mkdir(parents=True, exist_ok=True)
            self.log_path = self.diagnostic_dir / f'worker_{uuid.uuid4().hex}.log'
        process = mp.get_context('spawn').Process(target=solver_worker,
            args=(child, self.solver_name, str(self.log_path) if self.log_path is not None else None))
        process.daemon = True
        process.start()
        child.close()
        self.process, self.connection = process, parent
        if not parent.poll(60):
            self.close(force=True)
            raise RuntimeError('SAT-Prozess ist nicht innerhalb von 60s gestartet.')
        try:
            message = parent.recv()
        except (EOFError, OSError) as exc:
            failure = self.crash_result({}, 'startup', time.perf_counter(), exc)
            raise RuntimeError(failure['error']) from exc
        if message.get('kind') != 'ready':
            self.close(force=True)
            raise RuntimeError('SAT-Solver nicht verfuegbar: ' + message.get('error', str(message)))

    def crash_result(self, values, phase, sent, exc):
        """Exitcode vor Bereinigung erfassen: EOFError allein hat oft leeren Text."""
        process = self.process
        pid = process.pid if process is not None else None
        if process is not None:
            process.join(timeout=0.2)
        exitcode = process.exitcode if process is not None else None
        code_hex = f'0x{exitcode & 0xffffffff:08X}' if os.name == 'nt' and exitcode is not None else None
        log_path = str(self.log_path) if self.log_path is not None else None
        message = (f'{type(exc).__name__}: Solverprozess/Verbindung abgebrochen in Phase {phase}; '
                   f'PID={pid}, Exitcode={exitcode}' + (f' ({code_hex})' if code_hex else '') +
                   (f'; Log={log_path}' if log_path else ''))
        self.close(force=True)
        return {**values, 'status': 'ERROR', 'error_kind': 'worker_exit',
                'timeout': False, 'error': message, 'ipc_exception': repr(exc),
                'worker_pid': pid, 'worker_exitcode': exitcode, 'worker_exitcode_hex': code_hex,
                'worker_log': log_path, 'last_phase': phase,
                'total_seconds': None, 'measurement_complete': False,
                'observed_wall_seconds': time.perf_counter()-sent,
                'forward_validated': None, 'predecessor': None}

    def measure(self, target, condition, timeout, cancel_event=None):
        if self.process is None:
            self.start()
        # Start/Imports sind separat: Deadline beginnt beim Senden des Auftrags.
        sent = time.perf_counter()
        values = {'encoding_seconds': None, 'solver_setup_seconds': None, 'solver_seconds': None,
                  'validation_seconds': None, 'n_variables': int(target.size), 'n_clauses': None}
        phase = 'dispatch'
        try:
            self.connection.send({'target': target.tolist(), 'condition': condition})
        except (EOFError, OSError) as exc:
            return self.crash_result(values, phase, sent, exc)
        while True:
            if cancel_event is not None and cancel_event.is_set():
                self.close(force=True)
                raise CancelledError('Batch unterbrochen; aktuelles Board wird spaeter wiederholt.')
            remaining = timeout - (time.perf_counter() - sent)
            if remaining <= 0:
                observed = time.perf_counter() - sent
                self.close(force=True)
                return {**values, 'status': 'TIMEOUT', 'timeout': True, 'timeout_phase': phase,
                        'measurement_complete': False, 'total_seconds': None,
                        'observed_wall_seconds': observed, 'forward_validated': None, 'predecessor': None}
            # Kurzes Polling erlaubt Strg+C ohne Warten auf alle Solver-Timeouts.
            try:
                if not self.connection.poll(min(remaining, 0.1)):
                    continue
                message = self.connection.recv()
            except (EOFError, OSError) as exc:
                return self.crash_result(values, phase, sent, exc)
            if message['kind'] == 'done':
                message.pop('kind')
                message['observed_wall_seconds'] = time.perf_counter() - sent
                message['worker_log'] = str(self.log_path) if self.log_path is not None else None
                return message
            phase = message.get('phase', phase)
            values.update({k: v for k, v in message.items() if k not in ('kind', 'phase')})


def run_measurements(inputs, output='auswertungen/sat/results_sat_measurements', sizes=(5,10,15,20),
                     timeout=60.0, solver_name=DEFAULT_SOLVER, limit=None, seed=42, workers=1):
    if not np.isfinite(timeout) or timeout <= 0 or seed < 0 or (limit is not None and limit < 1):
        raise ValueError('Positives endliches Zeitlimit, positiver Stichprobenumfang, Seed >= 0 erforderlich.')
    if not isinstance(workers, int) or isinstance(workers, bool) or workers < 1:
        raise ValueError('--workers muss eine positive ganze Zahl sein.')
    combinations = discover(inputs, sizes, require_all=True)
    output = Path(output).resolve()
    descriptors, tasks = [], []
    # Alle Daten pruefen, bevor Ergebnisse geschrieben oder Solver gestartet werden.
    for (n, condition), folder in combinations.items():
        source = folder / 'test.npz'
        data = load_split(source, condition, n, 'test')
        if len(data['X']) == 0:
            raise ValueError(f'Leerer Testsplit: {source}')
        indices = np.arange(len(data['X'])) if limit is None else stratified_indices(
            data['X'], min(limit, len(data['X'])), np.random.SeedSequence([seed, n, int(condition == 'fixed_live')]))
        descriptors.append({'n': n, 'condition': condition, 'source': str(source),
                            'source_sha256': file_sha256(source), 'available': len(data['X']),
                            'selected': len(indices)})
        for index in indices:
            target = data['X'][index]
            tasks.append({'n': n, 'condition': condition, 'source_index': int(index),
                          'target_id': board_id(target), 'target': target.tolist(),
                          'target_density': float(target.mean()), 'target_population': int(target.sum()),
                          'ground_truth': 'reachable_by_verified_saved_predecessor'})
    source_dir = Path(__file__).resolve().parent
    # Resume nur bei identischen Quellen, Solver, Zeitlimit und Code.
    import gol.sat_encoding as encoding_module
    import gol.core as core_module
    config = {'schema_version': 1, 'solver': solver_name, 'timeout_seconds': timeout,
              'limit_per_dataset': limit, 'seed': seed, 'datasets': descriptors,
              'python_version': platform.python_version(), 'platform': platform.platform(),
              'numpy_version': np.__version__, 'pysat_version': importlib.metadata.version('python-sat'),
              'worker_count': workers, 'first_predecessor_only': True,
              'encoding_sha256': file_sha256(encoding_module.__file__),
              'forward_sha256': file_sha256(core_module.__file__),
              'measurement_script_sha256': file_sha256(source_dir / 'run_sat_measurements.py'),
              'data_helper_sha256': file_sha256(source_dir / 'experiment_data.py')}
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    manifest = output / 'manifest.json'
    if output.exists():
        if not manifest.is_file():
            raise ValueError('Ausgabeordner ohne manifest.json. Neuen --output-dir waehlen.')
        stored = json.loads(manifest.read_text(encoding='utf-8'))
        if stored.get('worker_count') != workers:
            raise ValueError(f"Dieser Ordner wurde mit {stored.get('worker_count')} Worker(n) angelegt. "
                             f"Fuer {workers} Worker neuen --output-dir waehlen; Laufzeiten nicht mischen.")
        if stored.get('fingerprint') != fingerprint:
            # Kontrollierte Kompatibilitaet ausschliesslich zur bekannten alten
            # seriellen Version. Quelldaten, Solver, Umgebung usw. muessen gleich sein.
            previous_config = {k: stored.get(k) for k in config}
            old_sha = stored.get('measurement_script_sha256')
            compatible_config = {**config, 'measurement_script_sha256': old_sha}
            recognized = (old_sha in (LEGACY_PARALLEL_SHA256, PRE_REORGANIZATION_SHA256)
                          or (workers == 1 and old_sha == LEGACY_SINGLE_WORKER_SHA256))
            old_fingerprint = hashlib.sha256(json.dumps(previous_config, sort_keys=True).encode()).hexdigest()
            if recognized and previous_config == compatible_config and stored.get('fingerprint') == old_fingerprint:
                fingerprint = old_fingerprint
                print('Vorhandener Lauf einer bekannten Vorversion erkannt; fertige Resultate bleiben erhalten.', flush=True)
            else:
                raise ValueError('Ausgabe passt nicht zu Einstellungen/Quelldaten/Code. Neuen --output-dir waehlen.')
    else:
        output.mkdir(parents=True)
        save_json(manifest, {**config, 'fingerprint': fingerprint, 'planned_boards': len(tasks)})
    completed = skipped = 0
    pending = []
    for task in tasks:
        path = output / 'records' / f"N{task['n']}" / task['condition'] / f"{task['target_id']}.json"
        if path.exists():
            old = json.loads(path.read_text(encoding='utf-8'))
            if old.get('fingerprint') != fingerprint or old.get('target_id') != task['target_id'] or old.get('target') != task['target']:
                raise ValueError(f'Unpassendes vorhandenes Ergebnis: {path}')
            if old.get('status') == 'UNSAT':
                raise RuntimeError(f'UNSAT trotz bekanntem Vorgaenger: {path}')
            if old.get('status') in ('SAT', 'TIMEOUT', 'UNKNOWN'):
                if old['status'] == 'SAT' and old.get('forward_validated') is not True:
                    raise ValueError(f'Nicht validiertes SAT-Ergebnis: {path}')
                skipped += 1
                continue
        pending.append((task, path))
    print(f"Vorhanden: {skipped}; offen: {len(pending)}; Worker: {workers}", flush=True)
    pool = None
    worker_list = []
    stop = threading.Event()

    def measure_and_save(worker, task, path):
        result = worker.measure(np.asarray(task['target'], dtype=np.uint8), task['condition'], timeout, stop)
        path.parent.mkdir(parents=True, exist_ok=True)
        save_json(path, {**task, **result, 'solver': solver_name, 'fingerprint': fingerprint,
                         'timeout_seconds': timeout, 'worker_count': workers,
                         'runner_sha256': config['measurement_script_sha256']})
        return result

    try:
        # Jeder Koordinationsthread kontrolliert genau einen eigenen Prozess.
        # Die rechenintensive Arbeit laeuft parallel in diesen Prozessen, ohne GIL.
        for _ in range(min(workers, len(pending))):
            worker = TimedWorker(solver_name, diagnostic_dir=output / 'diagnostics')
            worker_list.append(worker)
            worker.start()
        if worker_list:
            pool = ThreadPoolExecutor(max_workers=len(worker_list))
            iterator = iter(pending)
            active = {}

            def submit(worker):
                item = next(iterator, None)
                if item is not None:
                    task, path = item
                    active[pool.submit(measure_and_save, worker, task, path)] = (worker, task, path)

            for worker in worker_list:
                submit(worker)
            while active:
                finished, _ = wait(active, timeout=0.1, return_when=FIRST_COMPLETED)
                for future in finished:
                    worker, task, path = active.pop(future)
                    result = future.result()
                    completed += 1
                    print(f"[{completed+skipped}/{len(tasks)}] N={task['n']} {task['condition']} "
                          f"{task['target_id'][:10]}: {result['status']} "
                          f"({result['observed_wall_seconds']:.4f}s)", flush=True)
                    if result['status'] == 'ERROR' and result.get('error_kind') == 'worker_exit':
                        print('  Technischer Prozessabbruch; als ERROR gespeichert, weiter mit naechstem Board.\n  '
                              + result['error'], flush=True)
                    elif result['status'] in ('UNSAT', 'ERROR'):
                        raise RuntimeError(f"{result['status']} bei bekannt erreichbarem Ziel. Ergebnis: {path}. "
                                           + result.get('error', 'Encoding/Simulation untersuchen.'))
                    submit(worker)
    finally:
        stop.set()
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        for worker in worker_list:
            worker.close()
    from analyze_sat_measurements import analyze
    summary = analyze(output)
    errors = sum(d['ERROR'] for d in summary['datasets'])
    if errors:
        print(f'ACHTUNG: {errors} Fall/Faelle mit ERROR bleiben ungeloest; siehe records und diagnostics. '
              'Kein UNSAT-Nachweis. Ein Neustart versucht diese Faelle erneut.', flush=True)
    return {'new': completed, 'skipped': skipped, 'planned': len(tasks), 'errors': errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', nargs='+', default=['data_cnn_equal'])
    parser.add_argument('--output-dir', default='auswertungen/sat/results_sat_measurements')
    parser.add_argument('--sizes', type=int, nargs='+', default=[5,10,15,20])
    parser.add_argument('--timeout', type=float, default=60, help='Sekunden pro Board inkl. Encoding/Setup/Forward-Pruefung')
    parser.add_argument('--solver', default=DEFAULT_SOLVER)
    parser.add_argument('--limit-per-dataset', type=int, help='Optionaler Probelauf; Standard: alle Testboards')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--workers', type=int, default=1, help='Parallele Solverprozesse; Standard 1 fuer Laufzeitmessung')
    args = parser.parse_args()
    try:
        result = run_measurements(args.input, args.output_dir, args.sizes, args.timeout,
                                  args.solver, args.limit_per_dataset, args.seed, args.workers)
    except KeyboardInterrupt:
        print('\nAbgebrochen. Fertige Ergebnisse bleiben gespeichert; mit gleichem Command fortsetzen.')
        return
    except (ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f'Fertig: {result}')


if __name__ == '__main__':
    mp.freeze_support()
    main()
