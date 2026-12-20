"""CPU inference for frozen 12-layer variant C. All results are checked by two Life implementations."""
from pathlib import Path
from functools import lru_cache
import numpy as np
from boards import target_board,scalar_forward,encode_rect
from gol.core import step,Boundary
from gol.cell_repair import repair
from pysat.solvers import Solver

@lru_cache(maxsize=8)
def weights(n,condition):
    with np.load(Path(__file__).parent/'modelle'/f'N{n}_{condition}.npz') as data:
        return dict(data)

def predict(t,b):
    n=t.shape[0] if t.shape[0]==t.shape[1] else 20
    w=weights(n,'torus' if b==Boundary.WRAP else 'fixed_live')
    x=np.stack([t,np.ones_like(t)]).astype('float32')
    for i in range(12):
        layer=f'layers.{i}.'
        z=np.pad(x,((0,0),(1,1),(1,1)),mode='wrap' if b==Boundary.WRAP else 'constant')
        patches=np.lib.stride_tricks.sliding_window_view(z,(3,3),axis=(1,2))
        x=np.einsum('oijk,ihwjk->ohw',w[layer+'weight'],patches,optimize=True)+w[layer+'bias'][:,None,None]
        x=np.where(x<0,x*.01,x)
    logits=np.einsum('i,ihw->hw',w['head.weight'].ravel(),x)+w['head.bias'][0]
    return (logits>=0).astype(np.uint8)

def checked(t,b,v):
    v=np.asarray(v,np.uint8)
    y=step(v,b)
    if not np.array_equal(y,scalar_forward(v,b)):raise ValueError('Vorwärtsprüfungen widersprechen sich.')
    return v,y,int((t!=y).sum())

def solve(t,b,global_sat=False):
    if global_sat:
        with Solver(name='cadical300',bootstrap_with=encode_rect(t,b).clauses) as solver:
            if not solver.solve():return {'SAT':None}
            live={i for i in solver.get_model() if i>0}
            v=np.array([i+1 in live for i in range(t.size)]).reshape(t.shape)
            result=checked(t,b,v)
            if result[2]:raise ValueError('SAT-Prüfung fehlgeschlagen.')
            return {'SAT':result}
    v=predict(t,b)
    r=repair(t,v,b,with_sat=True,global_fallback=False)
    return {k:checked(t,b,a) for k,a in zip(['CNN','Zellkorrektur','Lokale SAT-Reparatur'],[v,r['pre_sat_candidate'],r['predecessor']])}

def worker(pipe,*args):
    try:pipe.send(solve(*args))
    except Exception as e:pipe.send(str(e))
    finally:pipe.close()
