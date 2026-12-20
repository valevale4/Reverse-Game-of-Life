"""Exact partial evaluation of Life with fixed predecessor cells.

Enumerate only free local bits. Frozen variables get unit clauses, allowing
the standard decoder to return a complete predecessor. No target is omitted.
"""
from itertools import product
import numpy as np
from pysat.formula import CNF
from .core import Boundary
from .sat_encoding import cell_variable
from .rect_grid import validate_rect as validate_target


def encode_restricted(target,candidate,free,boundary):
    target,candidate=validate_target(target),validate_target(candidate)
    free=np.asarray(free,dtype=bool)
    if target.shape!=candidate.shape or free.shape!=target.shape:raise ValueError('Mismatched shapes')
    if boundary not in (Boundary.WRAP,Boundary.FIXED_ONES):raise ValueError('Invalid boundary')
    h,w=target.shape;cnf=CNF()
    for r in range(h):
        for c in range(w):
            v=cell_variable(r,c,w)
            cnf.append([v,-v] if free[r,c] else [v if candidate[r,c] else -v])
    for r in range(h):
        for c in range(w):
            neighbors=[];fixed_count=0
            for dr,dc in product((-1,0,1),repeat=2):
                if dr==dc==0:continue
                rr,cc=r+dr,c+dc
                if boundary is Boundary.WRAP:rr,cc=rr%h,cc%w
                elif not (0<=rr<h and 0<=cc<w):
                    fixed_count+=1;continue
                if free[rr,cc]:neighbors.append(cell_variable(rr,cc,w))
                else:fixed_count+=int(candidate[rr,cc])
            center_free=bool(free[r,c])
            variables=([cell_variable(r,c,w)] if center_free else [])+neighbors
            for bits in product((0,1),repeat=len(variables)):
                center=bits[0] if center_free else int(candidate[r,c])
                count=fixed_count+sum(bits[1:] if center_free else bits)
                outcome=int(count==3 or (center==1 and count==2))
                if outcome!=target[r,c]:cnf.append([-v if bit else v for v,bit in zip(variables,bits)])
    return cnf
