"""Persistent isolated worker: hard per-board deadline, including CNF setup.

Process startup and forced shutdown are measured separately in wall_seconds.
The deadline starts at dispatch; no thread-based interruption of native SAT.
"""
import multiprocessing as mp
from time import perf_counter
import traceback
import faulthandler
import numpy as np
from experiment_data import CONDITIONS
from gol.core import step


def _worker(pipe):
    faulthandler.enable()
    try:
        from gol.local_repair import repair
        pipe.send({'kind': 'ready'})
        while True:
            task = pipe.recv()
            if task is None:
                return
            target, candidate, condition, radii, strategy, global_solver = task
            try:
                if strategy in ('bounded', 'compact', 'local'):
                    from gol.local_repair_v2 import repair as selected_repair
                elif strategy in ('regions','regions_unhinted'):
                    from gol.regional_repair import repair as selected_repair
                elif strategy in ('greedy','greedy_compact','greedy_local'):
                    from gol.cell_repair import repair as selected_repair
                elif strategy == 'legacy':
                    selected_repair = repair
                else:
                    raise ValueError('Unknown repair strategy')
                kwargs = {'compact': True} if strategy in ('compact','local') else {}
                if strategy == 'local':kwargs['global_fallback'] = False
                if strategy == 'regions_unhinted':kwargs['phase_hints'] = False
                if strategy in ('greedy_compact','greedy_local'):kwargs['with_sat'] = True
                if strategy == 'greedy_local':kwargs['global_fallback'] = False
                if strategy != 'legacy':kwargs['global_solver'] = global_solver
                result = selected_repair(target, candidate, CONDITIONS[condition], radii,
                                lambda r: pipe.send({'kind': 'progress', 'result': r}), **kwargs)
                pipe.send({'kind': 'done', 'result': result})
            except Exception:
                pipe.send({'kind': 'error', 'error': traceback.format_exc()})
    except (EOFError, BrokenPipeError):
        pass
    finally:
        pipe.close()


class RepairWorker:
    def __init__(self, strategy='legacy', global_solver='cadical195'):
        self.process = self.pipe = None
        self.strategy = strategy
        self.global_solver = global_solver

    def close(self):
        if self.process is not None:
            if self.process.is_alive():
                self.process.terminate()
            self.process.join(2)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(2)
            self.pipe.close()
            self.pipe = self.process = None

    def start(self):
        parent, child = mp.get_context('spawn').Pipe()
        self.pipe = parent
        self.process = mp.get_context('spawn').Process(target=_worker, args=(child,), daemon=True)
        self.process.start()
        child.close()
        if not parent.poll(60) or parent.recv().get('kind') != 'ready':
            self.close()
            raise RuntimeError('Repair worker failed to start')

    def measure(self, target, candidate, condition, timeout, radii=(1, 2, 3)):
        if not np.isfinite(timeout) or timeout <= 0:
            raise ValueError('Positive finite timeout required')
        before = perf_counter()
        wrong = int(np.count_nonzero(step(candidate, CONDITIONS[condition]) != target))
        fallback = dict(status='ALREADY_VALID' if wrong == 0 else 'TIMEOUT',
                        predecessor=candidate.tolist(), wrong_before=wrong, wrong_after=wrong,
                        changed_cells=0, valid=wrong == 0, attempts=[])
        if wrong == 0:
            return dict(fallback, total_seconds=perf_counter()-before,
                        wall_seconds=perf_counter()-before, startup_seconds=0.)
        if self.process is None:
            self.start()
        startup = perf_counter()-before
        sent = perf_counter()
        last = {}
        try:
            self.pipe.send((target, candidate, condition, radii, self.strategy, self.global_solver))
            while True:
                remaining = timeout - (perf_counter()-sent)
                if remaining <= 0:
                    if last.get('attempts') and last['attempts'][-1]['status'] == 'RUNNING':
                        last['attempts'][-1]['status'] = 'TIMEOUT'
                    self.close()
                    return dict(fallback, attempts=last.get('attempts', []),
                                total_seconds=timeout, wall_seconds=perf_counter()-before,
                                startup_seconds=startup)
                if not self.pipe.poll(min(remaining, .05)):
                    continue
                msg = self.pipe.recv()
                if msg['kind'] == 'error':
                    raise RuntimeError(msg['error'])
                last = msg['result']
                if msg['kind'] == 'done':
                    # Deadline includes IPC and verification, not just SAT search.
                    if perf_counter()-sent > timeout:
                        continue
                    board = np.asarray(last['predecessor'], dtype=np.uint8)
                    if last['valid'] and not np.array_equal(step(board, CONDITIONS[condition]), target):
                        raise RuntimeError('Parent forward validation failed')
                    last.update(wall_seconds=perf_counter()-before, startup_seconds=startup)
                    return last
        except (EOFError, BrokenPipeError, ConnectionResetError) as exc:
            # Native solver termination cannot be caught in the child. Preserve
            # the candidate and record a technical error, never UNSAT/TIMEOUT.
            elapsed = perf_counter()-sent
            process = self.process
            pid = process.pid if process is not None else None
            if process is not None:
                process.join(.2)
            code = process.exitcode if process is not None else None
            attempts = last.get('attempts', [])
            if attempts and attempts[-1]['status'] == 'RUNNING':
                attempts[-1]['status'] = 'ERROR'
            self.close()
            return dict(fallback, status='ERROR', attempts=attempts,
                        total_seconds=None, observed_repair_seconds=elapsed,
                        wall_seconds=perf_counter()-before, startup_seconds=startup,
                        measurement_complete=False, error_kind='worker_exit',
                        error=repr(exc), worker_pid=pid, worker_exitcode=code,
                        worker_exitcode_hex=f'0x{code & 0xffffffff:08X}' if code is not None else None)
        except BaseException:
            self.close()
            raise
