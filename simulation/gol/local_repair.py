"""Exact SAT repair near forward errors; unchanged candidate on failure.

No wall-clock guarantee in repair(): run through RepairWorker for a hard limit.
The full target CNF stays active. UNSAT under frozen cells is only local UNSAT.
"""
from time import perf_counter
import numpy as np
from pysat.solvers import Solver
from .core import Boundary, step
from .sat import DEFAULT_SOLVER
from .sat_encoding import validate_target, encode_predecessor, decode_model


def repair_mask(errors, boundary, radius):
    if boundary not in (Boundary.WRAP, Boundary.FIXED_ONES):
        raise ValueError('Invalid boundary')
    if not isinstance(radius, int) or isinstance(radius, bool) or radius < 1:
        raise ValueError('Radius must be a positive integer')
    errors = np.asarray(errors, dtype=bool)
    if errors.ndim != 2 or min(errors.shape) < 3:
        raise ValueError('Error map dimensions must be at least three')
    h, w = errors.shape
    mask = np.zeros_like(errors)
    for r, c in np.argwhere(errors):
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                rr, cc = r + dr, c + dc
                if boundary is Boundary.WRAP:
                    mask[rr % h, cc % w] = True
                elif 0 <= rr < h and 0 <= cc < w:
                    mask[rr, cc] = True
    return mask


def repair(target, candidate, boundary, radii=(1, 2, 3), progress=None):
    """Expand only after proven local UNSAT; never silently use a global fallback.

    The union of error neighbourhoods CAN cover the full board. Such attempts
    are explicitly marked global_scope, rather than presented as local repairs.
    """
    started = perf_counter()
    target, candidate = validate_target(target), validate_target(candidate)
    if target.shape != candidate.shape:
        raise ValueError('Target and candidate shapes differ')
    if not radii or tuple(sorted(set(radii))) != tuple(radii):
        raise ValueError('Radii must be strictly increasing')
    errors = step(candidate, boundary) != target
    masks = [repair_mask(errors, boundary, r) for r in radii]
    result = dict(status='ALREADY_VALID', predecessor=candidate.tolist(),
                  wrong_before=int(errors.sum()), wrong_after=int(errors.sum()),
                  changed_cells=0, attempts=[], valid=not errors.any(),
                  encoding_seconds=0., solver_setup_seconds=0., solver_seconds=0.)
    def finish(status):
        result.update(status=status, total_seconds=perf_counter()-started)
        return result
    if not errors.any():
        return finish('ALREADY_VALID')
    before = perf_counter()
    cnf = encode_predecessor(target, boundary)
    result['encoding_seconds'] = perf_counter()-before
    before = perf_counter()
    with Solver(name=DEFAULT_SOLVER) as solver:
        for clause in cnf.clauses:
            solver.add_clause(clause)
        literals = [i if bit else -i for i, bit in enumerate(candidate.ravel(), 1)]
        solver.set_phases(literals)
        result['solver_setup_seconds'] = perf_counter()-before
        last_mask = None
        for radius, mask in zip(radii, masks):
            if last_mask is not None and np.array_equal(mask, last_mask):
                continue
            last_mask = mask
            assumptions = [lit for lit, free in zip(literals, mask.ravel()) if not free]
            attempt = dict(radius=radius, free_cells=int(mask.sum()),
                           global_scope=bool(mask.all()), status='RUNNING')
            result['attempts'].append(attempt)
            if progress:
                progress(result)
            before = perf_counter()
            raw = solver.solve(assumptions=assumptions)
            elapsed = perf_counter()-before
            result['solver_seconds'] += elapsed
            attempt.update(status='SAT' if raw else 'UNSAT' if raw is False else 'UNKNOWN',
                           seconds=elapsed)
            if raw is True:
                board = decode_model(solver.get_model(), len(target))
                if not np.array_equal(board[~mask], candidate[~mask]):
                    raise RuntimeError('Frozen cells changed')
                if not np.array_equal(step(board, boundary), target):
                    raise RuntimeError('Invalid SAT repair')
                result.update(predecessor=board.tolist(), valid=True, wrong_after=0,
                              changed_cells=int(np.count_nonzero(board != candidate)))
                return finish('REPAIRED')
            if raw is None:
                return finish('UNKNOWN')
            if mask.all():
                return finish('UNSAT')
    return finish('LOCAL_UNSAT')
