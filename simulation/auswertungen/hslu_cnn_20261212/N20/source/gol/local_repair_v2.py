"""Bounded local attempts followed by clean, unrestricted SAT.

Local searches each receive 100 conflicts, not 100 seconds. The external
RepairWorker still enforces one shared wall-clock deadline. Search budgets are
fixed design choices, not fitted against the evaluation scores.
"""
from time import perf_counter
import numpy as np
from pysat.solvers import Solver
from .core import step
from .sat_encoding import encode_predecessor
from .rect_grid import validate_rect as validate_target, decode_rect
from .local_repair import repair_mask
from .restricted_encoding import encode_restricted

LOCAL_CONFLICTS = 100
LOCAL_SOLVER = 'glucose3'  # Avoid native heap corruption in this Windows CaDiCaL solve_limited build.
MAX_LOCAL_FRACTION = .5


def repair(target, candidate, boundary, radii=(1,2,3), progress=None, compact=False,
           global_solver='cadical195', global_fallback=True):
    start=perf_counter()
    target,candidate=validate_target(target),validate_target(candidate)
    if target.shape!=candidate.shape:raise ValueError('Mismatched shapes')
    if target.shape[0]!=target.shape[1] and (not compact or global_fallback):
        raise ValueError('Rectangular repair requires compact encoding and no global fallback')
    if not radii or tuple(sorted(set(radii)))!=tuple(radii):raise ValueError('Increasing radii required')
    errors=step(candidate,boundary)!=target
    result=dict(status='ALREADY_VALID',predecessor=candidate.tolist(),
                wrong_before=int(errors.sum()),wrong_after=int(errors.sum()),
                changed_cells=0,attempts=[],valid=not errors.any(),
                encoding_seconds=0.,solver_setup_seconds=0.,solver_seconds=0.,
                strategy='bounded_local_then_sat',local_conflicts=LOCAL_CONFLICTS,
                local_solver=LOCAL_SOLVER,global_solver=global_solver,
                max_local_fraction=MAX_LOCAL_FRACTION,global_fallback=global_fallback)
    def finish(status):
        result.update(status=status,total_seconds=perf_counter()-start)
        return result
    if not errors.any():return finish('ALREADY_VALID')
    cnf=None
    if not compact:
        before=perf_counter();cnf=encode_predecessor(target,boundary)
        result['encoding_seconds']=perf_counter()-before
    result['compact_encoding']=compact
    literals=[i if bit else -i for i,bit in enumerate(candidate.ravel(),1)]
    masks=[]
    for radius in radii:
        mask=repair_mask(errors,boundary,radius)
        if mask.mean()>MAX_LOCAL_FRACTION:break
        if masks and np.array_equal(mask,masks[-1][1]):continue
        masks.append((radius,mask))
    # A fresh global solver avoids inherited assumptions, phases and heuristics.
    for radius,mask in masks+([(None,np.ones_like(errors))] if global_fallback else []):
        local=radius is not None
        attempt=dict(radius=radius,free_cells=int(mask.sum()),global_scope=not local,
                     status='RUNNING',conflict_budget=LOCAL_CONFLICTS if local else None)
        result['attempts'].append(attempt)
        if progress:progress(result)
        if compact:
            before=perf_counter()
            cnf=encode_restricted(target,candidate,mask,boundary) if local else encode_predecessor(target,boundary)
            result['encoding_seconds']+=perf_counter()-before
        attempt['clauses']=len(cnf.clauses)
        before=perf_counter()
        attempt['solver']=LOCAL_SOLVER if local else global_solver
        with Solver(name=attempt['solver']) as solver:
            for clause in cnf.clauses:solver.add_clause(clause)
            result['solver_setup_seconds']+=perf_counter()-before
            before=perf_counter()
            if local:
                solver.set_phases(literals)
                solver.conf_budget(LOCAL_CONFLICTS)
                raw=solver.solve_limited(assumptions=[] if compact else [v for v,free in zip(literals,mask.ravel()) if not free])
            else:
                # Exactly the unhinted search used by the SAT-only reference.
                raw=solver.solve()
            elapsed=perf_counter()-before
            result['solver_seconds']+=elapsed
            attempt.update(status='SAT' if raw is True else 'UNSAT' if raw is False else 'UNKNOWN',
                           seconds=elapsed,statistics=solver.accum_stats())
            if raw is True:
                board=decode_rect(solver.get_model(),target.shape)
                if not np.array_equal(board[~mask],candidate[~mask]):raise RuntimeError('Frozen cells changed')
                if not np.array_equal(step(board,boundary),target):raise RuntimeError('Invalid repair')
                result.update(valid=True,predecessor=board.tolist(),wrong_after=0,
                              changed_cells=int(np.count_nonzero(board!=candidate)))
                return finish('REPAIRED')
            if not local:return finish('UNSAT' if raw is False else 'UNKNOWN')
    # Preserve the original prediction if bounded local searches cannot prove
    # a complete solution. This does not claim global unsatisfiability.
    if not global_fallback:
        return finish('LOCAL_LIMIT' if not masks or any(a['status']=='UNKNOWN' for a in result['attempts']) else 'LOCAL_UNSAT')
    raise AssertionError('Global fallback missing')
