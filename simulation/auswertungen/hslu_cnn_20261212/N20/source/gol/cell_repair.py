"""Exact single-flip error descent without SAT, optionally before compact SAT."""
from functools import lru_cache
from itertools import product
from time import perf_counter
import numpy as np
from .core import Boundary,step,neighbor_counts
from .rect_grid import validate_rect as validate_target

MAX_FLIPS=32

@lru_cache(maxsize=16)
def affected_indices(n,boundary,width=None):
    width=n if width is None else width
    rr,cc=np.indices((n,width));rr=rr.ravel();cc=cc.ravel()
    indices=[];valid=[]
    for dr,dc in product((-1,0,1),repeat=2):
        r,c=rr+dr,cc+dc
        valid.append(np.ones(n*width,bool) if boundary is Boundary.WRAP else (r>=0)&(r<n)&(c>=0)&(c<width))
        indices.append((r%n)*width+c%width)
    return np.array(indices).T,np.array(valid).T

def flip_gains(target,candidate,boundary):
    """Exact reduction in target mismatches for every possible single flip."""
    indices,valid=affected_indices(target.shape[0],boundary,target.shape[1])
    flat=candidate.ravel();counts=neighbor_counts(candidate,boundary).ravel().astype(np.int16)
    old=(counts==3)|((flat==1)&(counts==2))
    new_counts=counts[indices]+(1-2*flat.astype(np.int16))[:,None]
    new_counts[:,4]=counts
    centers=flat[indices].copy();centers[:,4]=1-flat
    new=(new_counts==3)|((centers==1)&(new_counts==2))
    target_values=target.ravel()[indices]
    gain=((old[indices]!=target_values).astype(np.int16)-(new!=target_values).astype(np.int16))*valid
    return gain.sum(axis=1).reshape(candidate.shape)

def repair(target,candidate,boundary,radii=(1,2,3),progress=None,global_solver='cadical195',with_sat=False,global_fallback=True):
    start=perf_counter()
    target,candidate=validate_target(target),validate_target(candidate)
    if target.shape!=candidate.shape:raise ValueError('Mismatched shapes')
    if boundary not in (Boundary.WRAP,Boundary.FIXED_ONES):raise ValueError('Invalid boundary')
    current=candidate.copy();wrong_before=int(np.count_nonzero(step(current,boundary)!=target))
    wrong=wrong_before;flips=[]
    for _ in range(MAX_FLIPS):
        if wrong==0:break
        gains=flip_gains(target,current,boundary)
        index=int(np.argmax(gains));gain=int(gains.flat[index])
        if gain<=0:break
        current.flat[index]^=1;wrong-=gain;flips.append(index)
    actual=int(np.count_nonzero(step(current,boundary)!=target))
    if actual!=wrong:raise RuntimeError('Flip score differs from exact forward check')
    details=dict(greedy_seconds=perf_counter()-start,greedy_flips=flips,greedy_max_flips=MAX_FLIPS,
                 pre_sat_wrong=wrong,pre_sat_candidate=current.tolist())
    result=dict(status='ALREADY_VALID' if wrong_before==0 else 'REPAIRED' if wrong==0 else 'IMPROVED' if wrong<wrong_before else 'UNCHANGED',
        predecessor=current.tolist(),valid=wrong==0,wrong_before=wrong_before,wrong_after=wrong,
        changed_cells=int(np.count_nonzero(current!=candidate)),attempts=[],
        strategy='cell_descent_then_compact' if with_sat else 'cell_descent',**details)
    if with_sat and wrong:
        if progress:progress(result)
        from .local_repair_v2 import repair as sat_repair
        result=sat_repair(target,current,boundary,radii,progress,compact=True,global_solver=global_solver,global_fallback=global_fallback)
        result.update(strategy='cell_descent_then_compact',wrong_before=wrong_before,**details)
        result['changed_cells']=int(np.count_nonzero(np.asarray(result['predecessor'])!=candidate))
    result['total_seconds']=perf_counter()-start
    return result
