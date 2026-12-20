"""Dichteversuch: gleiche gespeicherte Ziele fuer Brute Force und SAT.

python run_density_batch.py --method bruteforce
python run_density_batch.py --method sat
python run_density_batch.py --method both --count 100 --workers 4

Neben run_sat.py ablegen. Beide Verfahren stoppen nach zwei Vorgaengern (Klassen 0, 1, >=2).
Ein Ausgabeordner gehoert zu genau einer Konfiguration. Erneuter Aufruf setzt
fehlende/unvollstaendige Laeufe fort. Fertige Ergebnisse werden beibehalten.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import multiprocessing
from pathlib import Path
import platform
import traceback

import numpy as np
from gol.core import Boundary, step, step_batch

BOUNDARIES = {'torus': Boundary.WRAP, 'fixed_live': Boundary.FIXED_ONES}
ROOT = Path(__file__).resolve().parent


def atomic_json(path, data):
    path = Path(path)
    tmp = path.with_suffix('.json.partial')
    tmp.write_text(json.dumps(data, indent=2), encoding='utf-8')
    tmp.replace(path)


def make_cases(n, densities, count, start_seed, conditions):
    cases = []
    for density in densities:
        for seed in range(start_seed, start_seed + count):
            # Selber Seed je Dichte: gepaarte Versuche mit denselben Zufallszahlen.
            base = (np.random.Generator(np.random.PCG64(seed)).random((n,n)) < density).astype(np.uint8)
            for boundary in conditions:
                target = base.copy()
                zero = boundary == 'fixed_live'
                if zero:
                    target[0,0] = target[0,-1] = target[-1,0] = target[-1,-1] = 0
                label = format(density, '.12g').replace('.', 'p')
                cases.append(dict(case_id=f'N{n}_d{label}_seed{seed}_{boundary}',
                    grid_size=n, density=density, actual_density=float(target.mean()),
                    seed=seed, boundary=boundary, force_zero_corners=zero,
                    target_board=target.tolist(),
                    target_sha256=hashlib.sha256(target.tobytes()).hexdigest()))
    return cases


@contextmanager
def result_writer(path, metadata):
    """Alle Boards zeilenweise speichern, ohne die SAT-Loesungsmenge im RAM."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.json.partial')
    with tmp.open('w', encoding='utf-8') as stream:
        stream.write(json.dumps(metadata, indent=2)[:-2])
        stream.write(',\n  "predecessors": [\n')
        found = [0]
        def append(board):
            stream.write((',' if found[0] else '') + json.dumps(board.tolist(), separators=(',', ':')) + '\n')
            found[0] += 1
        summary = {}
        yield append, found, summary
        stream.write('  ],\n')
        stream.write(json.dumps(summary, indent=2)[2:])
        stream.write('\n')
    tmp.replace(path)


def run_case(case, method, folder, chunk_size, conf_budget):
    """Ein separater Prozess pro Auftrag; ein frischer SAT-Solver je Ziel."""
    n = case['grid_size']
    target = np.array(case['target_board'], dtype=np.uint8)
    boundary = BOUNDARIES[case['boundary']]
    path = Path(folder) / method / (case['case_id'] + '.json')
    metadata = dict(case, schema='life_density_result_v1', method=method,
                    python_version=platform.python_version(), numpy_version=np.__version__, max_solutions=2)
    if method == 'sat':
        import pysat
        from gol.sat import DEFAULT_SOLVER
        metadata.update(solver=DEFAULT_SOLVER, pysat_version=pysat.__version__, conf_budget=conf_budget)
    complete = False
    reason = 'unknown'
    with result_writer(path, metadata) as (append, found, summary):
        if method == 'bruteforce':
            # Exhaustiv wie bisher, aber mehrere Kandidaten pro Forward-Aufruf.
            # Keine neue GoL-Regel: vorhandene step_batch-Engine verwenden.
            total = 1 << (n*n)
            bits = np.arange(n*n, dtype=np.uint64)
            checked = 0
            for start in range(0, total, chunk_size):
                ids = np.arange(start, min(total, start+chunk_size), dtype=np.uint64)
                boards = ((ids[:,None] >> bits) & 1).astype(np.uint8).reshape(-1,n,n)
                successors = step_batch(boards, boundary)
                matches = np.flatnonzero(np.all(successors == target, axis=(1,2)))
                for idx in matches:
                    board = boards[idx]
                    if not np.array_equal(step(board, boundary), target):
                        raise RuntimeError('Forward-Validierung fehlgeschlagen')
                    append(board)
                    if found[0] == 2:
                        break
                checked += len(ids)  # Ganzer Block wurde vorwaerts berechnet.
                if found[0] == 2:
                    reason = 'solution_limit'
                    break
            else:
                complete, reason = True, 'exhausted'
            summary.update(checked_candidates=checked, total_candidates=total)
        else:
            from pysat.solvers import Solver
            from gol.sat_encoding import encode_predecessor, decode_model, blocking_clause
            cnf = encode_predecessor(target, boundary)
            summary.update(n_variables=cnf.nv, n_clauses=len(cnf.clauses))
            with Solver(name=metadata['solver']) as solver:
                for clause in cnf.clauses:
                    solver.add_clause(clause)
                while True:
                    if conf_budget is None:
                        status = solver.solve()
                    else:
                        solver.conf_budget(conf_budget)
                        status = solver.solve_limited()
                    if status is False:
                        complete, reason = True, 'exhausted'
                        break
                    if status is None:
                        reason = 'conflict_budget'
                        break
                    board = decode_model(solver.get_model(), n)
                    if not np.array_equal(step(board, boundary), target):
                        raise RuntimeError('Forward-Validierung fehlgeschlagen')
                    append(board)
                    if found[0] == 2:
                        reason = 'solution_limit'
                        break
                    # Nur Zellen dieses Vorgangers fuer DIESES Ziel blockieren.
                    solver.add_clause(blocking_clause(board))
        summary.update(classification_complete=complete or found[0] >= 2,
            predecessor_class='2+' if found[0] >= 2 else str(found[0]) if complete else None,
            predecessor_count=found[0],
            exact_predecessor_count=found[0] if complete else None,
            complete_enumeration=complete, stop_reason=reason,
            status='SAT' if found[0] else 'UNSAT' if complete else 'UNKNOWN',
            all_solutions_forward_validated=True)
    return method, case['case_id'], found[0], complete or found[0] >= 2


def read_metadata(path):
    """Metadaten lesen, das grosse Board-Array zeilenweise ueberspringen."""
    parts = []
    inside = False
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            if line.strip() == '"predecessors": [':
                inside = True
                parts.append('"predecessors": [],\n')
            elif inside:
                if line.strip() == '],':
                    inside = False
            else:
                parts.append(line)
    return json.loads(''.join(parts))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--method', choices=['bruteforce','sat','both'], default='bruteforce')
    p.add_argument('--n', type=int, default=5)
    p.add_argument('--count', '--seed-count', dest='count', type=int, default=1000, help='Seeds PRO Dichte und Bedingung')
    p.add_argument('--start-seed', type=int, default=0)
    p.add_argument('--densities', type=float, nargs='+', default=[i/10 for i in range(1,10)])
    p.add_argument('--condition', choices=['both','torus','fixed_live'], default='both')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--max', '--all', dest='enumerate_all', action='store_true', help='Veralteter Parameter; auch damit gilt jetzt das feste Limit von 2')
    p.add_argument('--conf-budget', type=int, help='Optionales SAT-Konfliktbudget pro Aufruf; kann unvollstaendige Ergebnisse liefern')
    p.add_argument('--chunk-size', type=int, default=8192)
    p.add_argument('--output-dir', type=Path, default=ROOT/'auswertungen/results_density_classification')
    a = p.parse_args()
    if not 3 <= a.n <= 20:
        p.error('N muss zwischen 3 und 20 liegen')
    if a.n > 5 and a.method != 'sat':
        p.error('Fuer N > 5 nur --method sat verwenden; Brute Force ist hier nicht praktikabel.')
    if min(a.count,a.workers,a.chunk_size) < 1 or a.start_seed < 0:
        p.error('count/workers/chunk-size muessen positiv und start-seed >= 0 sein')
    if not all(np.isfinite(d) and 0 <= d <= 1 for d in a.densities) or len(set(a.densities)) != len(a.densities):
        p.error('Dichten muessen eindeutige Zahlen zwischen 0 und 1 sein')
    if a.conf_budget is not None and a.conf_budget < 1:
        p.error('conf-budget muss positiv sein')
    if a.enumerate_all:
        print('Hinweis: --max/--all ist nicht mehr erforderlich; es werden hoechstens 2 Vorgaenger gesucht.', flush=True)
    if a.method in ('sat','both'):
        try:
            from gol.sat import DEFAULT_SOLVER
            from pysat.solvers import Solver
            with Solver(name=DEFAULT_SOLVER):
                pass
        except (ImportError, RuntimeError) as exc:
            p.error(f'SAT nicht verfuegbar: {exc}. Bitte python -m pip install -r requirements_sat.txt ausfuehren.')
    conditions = list(BOUNDARIES) if a.condition == 'both' else [a.condition]
    cases = make_cases(a.n, sorted(a.densities), a.count, a.start_seed, conditions)
    if len({c['case_id'] for c in cases}) != len(cases):
        p.error('Dichten liegen zu nahe beieinander fuer eindeutige Dateinamen')
    folder = a.output_dir.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    manifest_path = folder/'targets.json'
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding='utf-8'))
        if old.get('schema') != 'life_density_targets_v1' or old.get('cases') != cases:
            p.error('Ausgabeordner enthaelt andere Ziele. Gleiche Parameter oder neuen --output-dir verwenden.')
    else:
        atomic_json(manifest_path, dict(schema='life_density_targets_v1',
            created_at_utc=datetime.now(timezone.utc).isoformat(),
            generation='PCG64(seed), uniform < density; fixed_live: target corners set to 0', cases=cases))
    methods = ['bruteforce','sat'] if a.method == 'both' else [a.method]
    jobs = []
    for method in methods:
        for case in cases:
            result_path = folder/method/(case['case_id']+'.json')
            if result_path.exists():
                old = read_metadata(result_path)
                if any(old.get(k) != v for k,v in case.items()) or old.get('method') != method:
                    p.error(f'Falsche Metadaten in {result_path}')
                if old.get('complete_enumeration') or old.get('predecessor_count', 0) >= 2:
                    continue
            jobs.append((case,method))
    print(f'{len(cases)} Ziele je Verfahren; {len(jobs)} offene Auftraege; {a.workers} Worker.\n{folder}',flush=True)
    failures = []
    with ProcessPoolExecutor(max_workers=a.workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        futures = {pool.submit(run_case,c,m,str(folder),a.chunk_size,a.conf_budget):(c,m) for c,m in jobs}
        for i, future in enumerate(as_completed(futures),1):
            case, method = futures[future]
            try:
                method, ident, count, complete = future.result()
                print(f'[{i}/{len(jobs)}] {method} {ident}: {count} Vorgaenger gefunden; Klasse bestimmt={complete}',flush=True)
                if not complete:
                    failures.append(dict(case_id=ident,method=method,error='unvollstaendig'))
            except Exception:
                failures.append(dict(case_id=case['case_id'],method=method,error=traceback.format_exc()))
                print(f'[{i}/{len(jobs)}] FEHLER {method} {case["case_id"]}: {failures[-1]["error"]}',flush=True)
    atomic_json(folder/'last_run.json',dict(methods=methods,jobs=len(jobs),failures=failures))
    print(f'Fertig. Fehler/unvollstaendig: {len(failures)}. Analyse: python analyze_density_batch.py --input "{folder}"')
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
