from itertools import product
import numpy as np
from pysat.formula import CNF
from gol.core import Boundary, step, validate_grid

GLYPHS={
 'H':['101','101','111','101','101'],
 'S':['111','100','111','001','111'],
 'L':['100','100','100','100','111'],
 'U':['101','101','101','101','111'],
}

def target_board(gap,margin=1):
 letters=[np.array([[int(v) for v in row] for row in GLYPHS[c]],dtype=np.uint8) for c in 'HSLU']
 interior=np.concatenate([a for i,letter in enumerate(letters) for a in ([np.zeros((5,gap),dtype=np.uint8),letter] if i else [letter])],axis=1)
 return np.pad(interior,margin)

def encode_rect(target,boundary):
 target=validate_grid(target);h,w=target.shape
 if min(h,w)<3:raise ValueError('Both dimensions must be at least three')
 cnf=CNF();cnf.extend([[v,-v] for v in range(1,h*w+1)])
 for r,c in product(range(h),range(w)):
  variables=[1+r*w+c];outside=0
  for dr,dc in product((-1,0,1),repeat=2):
   if dr==dc==0:continue
   rr,cc=r+dr,c+dc
   if boundary is Boundary.WRAP:variables.append(1+(rr%h)*w+cc%w)
   elif 0<=rr<h and 0<=cc<w:variables.append(1+rr*w+cc)
   else:outside+=1
  if outside>3:
   if target[r,c]:cnf.extend([[1],[-1]])  # Contradiction, including for CaDiCaL 3 bootstrap
   continue
  for bits in product((0,1),repeat=len(variables)):
   count=outside+sum(bits[1:]);value=int(count==3 or (bits[0] and count==2))
   if value!=target[r,c]:cnf.append([-v if b else v for v,b in zip(variables,bits)])
 return cnf

def scalar_forward(board,boundary):
 h,w=board.shape;result=np.zeros_like(board)
 for r,c in product(range(h),range(w)):
  count=0
  for dr,dc in product((-1,0,1),repeat=2):
   if dr==dc==0:continue
   rr,cc=r+dr,c+dc
   count+=int(board[rr%h,cc%w]) if boundary is Boundary.WRAP else int(board[rr,cc]) if 0<=rr<h and 0<=cc<w else 1
  result[r,c]=count==3 or (board[r,c] and count==2)
 return result


