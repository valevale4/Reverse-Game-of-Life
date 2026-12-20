"""Independent Life constraint components, with a single external board deadline.

Two free predecessor cells belong together when they can affect the same
target cell (Chebyshev distance <= 2, including wrap). Never split by visual
adjacency alone. Expand only remaining errors; no unrestricted fallback.
"""
from itertools import product
from time import perf_counter
import numpy as np
from pysat.formula import CNF
from pysat.solvers import Solver
from .core import Boundary, step
from .local_repair import repair_mask
from .sat_encoding import validate_target


def neighborhood(r, c, n, boundary, radius):
    for dr, dc in product(range(-radius, radius+1), repeat=2):
        rr, cc = r+dr, c+dc
        if boundary is Boundary.WRAP:
            yield rr % n, cc % n
        elif 0 <= rr < n and 0 <= cc < n:
            yield rr, cc


def components(free, boundary):
    """Components of the free-variable/target-constraint dependency graph."""
    remaining = set(map(tuple, np.argwhere(free)))
    result = []
    while remaining:
        seed = min(remaining);remaining.remove(seed)
        stack = [seed];cells = [seed]
        while stack:
            r, c = stack.pop()
            for point in neighborhood(r,c,len(free),boundary,2):
                if point in remaining:
                    remaining.remove(point);stack.append(point);cells.append(point)
        mask = np.zeros_like(free,dtype=bool)
        for point in cells:mask[point] = True
        result.append(mask)
    return sorted(result,key=lambda m:(int(m.sum()),int(np.flatnonzero(m)[0])))


def encode_region(target, candidate, free, boundary):
    """Compact IDs only for free cells; constrain all affected target cells.

    Other incorrect targets are deliberately outside this subproblem. They
    belong to other components and are checked before accepting a full board.
    """
    cells = list(map(tuple,np.argwhere(free)))
    ids = {point:i+1 for i,point in enumerate(cells)}
    affected = repair_mask(free,boundary,1)
    cnf = CNF()
    for v in ids.values():cnf.append([v,-v])
    n = len(target)
    for r,c in np.argwhere(affected):
        center_id = ids.get((r,c));neighbors = [];fixed_count = 0
        for dr,dc in product((-1,0,1),repeat=2):
            if dr == dc == 0:continue
            rr,cc = r+dr,c+dc
            if boundary is Boundary.WRAP:rr,cc = rr%n,cc%n
            elif not (0<=rr<n and 0<=cc<n):
                fixed_count += 1;continue
            v = ids.get((rr,cc))
            if v is None:fixed_count += int(candidate[rr,cc])
            else:neighbors.append(v)
        variables = ([center_id] if center_id is not None else [])+neighbors
        for bits in product((0,1),repeat=len(variables)):
            center = bits[0] if center_id is not None else int(candidate[r,c])
            count = fixed_count+sum(bits[1:] if center_id is not None else bits)
            outcome = int(count==3 or (center==1 and count==2))
            if outcome != target[r,c]:cnf.append([-v if b else v for v,b in zip(variables,bits)])
    return cnf,cells,affected


def repair(target,candidate,boundary,radii=(1,2,3),progress=None,global_solver='cadical195',phase_hints=True):
    start = perf_counter()
    target,candidate = validate_target(target),validate_target(candidate)
    if target.shape != candidate.shape:raise ValueError('Mismatched shapes')
    if boundary not in (Boundary.WRAP,Boundary.FIXED_ONES):raise ValueError('Invalid boundary')
    if not radii or min(radii)<1 or tuple(sorted(set(radii)))!=tuple(radii):raise ValueError('Increasing positive radii required')
    current = candidate.copy();errors = step(current,boundary)!=target
    result = dict(status='ALREADY_VALID',predecessor=candidate.tolist(),valid=not errors.any(),
        wrong_before=int(errors.sum()),wrong_after=int(errors.sum()),changed_cells=0,
        strategy='independent_regions',attempts=[],encoding_seconds=0.,solver_setup_seconds=0.,
        solver_seconds=0.,regional_solver=global_solver,global_fallback=False,
        committed_regions=0,search_wrong_after=int(errors.sum()),phase_hints=phase_hints)
    def finish(status):
        result.update(status=status,total_seconds=perf_counter()-start)
        return result
    if not errors.any():return finish('ALREADY_VALID')
    for radius in radii:
        errors = step(current,boundary)!=target
        free = repair_mask(errors,boundary,radius)
        groups = components(free,boundary)
        for index,mask in enumerate(groups):
            attempt = dict(radius=radius,component=index+1,components_in_round=len(groups),
                free_cells=int(mask.sum()),global_scope=bool(mask.all()),status='RUNNING',
                solver=global_solver,conflict_budget=None,
                free_indices=np.flatnonzero(mask).tolist())
            result['attempts'].append(attempt)
            if progress:progress(result)
            before = perf_counter();cnf,cells,affected = encode_region(target,current,mask,boundary)
            result['encoding_seconds'] += perf_counter()-before
            attempt.update(clauses=len(cnf.clauses),variables=len(cells),affected_targets=int(affected.sum()))
            if progress:progress(result)
            before = perf_counter()
            with Solver(name=global_solver) as solver:
                for clause in cnf.clauses:solver.add_clause(clause)
                if phase_hints:
                    solver.set_phases([i+1 if current[p] else -(i+1) for i,p in enumerate(cells)])
                result['solver_setup_seconds'] += perf_counter()-before
                before = perf_counter();raw = solver.solve();elapsed = perf_counter()-before
                result['solver_seconds'] += elapsed
                attempt.update(status='SAT' if raw else 'UNSAT',seconds=elapsed,statistics=solver.accum_stats())
                if raw:
                    model = {abs(v):v>0 for v in solver.get_model()}
                    changed = current.copy()
                    for i,point in enumerate(cells):changed[point] = model[i+1]
                    after = step(changed,boundary)!=target
                    if after[affected].any() or not np.array_equal(after[~affected],errors[~affected]):
                        raise RuntimeError('Regional repair damaged a protected target')
                    current,errors = changed,after
                    result['committed_regions'] += 1
                    result['search_wrong_after'] = int(errors.sum())
                    if not errors.any():
                        result.update(valid=True,predecessor=current.tolist(),wrong_after=0,
                                      changed_cells=int(np.count_nonzero(current!=candidate)))
                        return finish('REPAIRED')
            if progress:progress(result)
    # Partial improvements are diagnostic only, not counted as solved. Preserve
    # the original prediction on failure, consistently with other strategies.
    return finish('LOCAL_UNSAT')
