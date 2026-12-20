"""Four predetermined rectangular HSLU targets, one bounded exact search each."""
from pathlib import Path
from itertools import product
import json, hashlib, time, multiprocessing as mp, argparse, platform
import numpy as np
from pysat.formula import CNF
from pysat.solvers import Solver
from gol.core import Boundary, step, validate_grid

OUT=Path(__file__).resolve().parent/'auswertungen/hslu_20261211'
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
   if target[r,c]:cnf.append([])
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

def worker(target,condition,pipe):
 try:
  boundary=Boundary.WRAP if condition=='torus' else Boundary.FIXED_ONES
  start=time.perf_counter();cnf=encode_rect(target,boundary);encoded=time.perf_counter()
  with Solver(name='cadical195',bootstrap_with=cnf.clauses) as solver:
   setup=time.perf_counter();sat=solver.solve();solved=time.perf_counter()
   result=dict(status='SAT' if sat else 'UNSAT',encoding_seconds=encoded-start,setup_seconds=setup-encoded,solve_seconds=solved-setup,variables=cnf.nv,clauses=len(cnf.clauses))
   if sat:
    positive={v for v in solver.get_model() if v>0}
    board=np.array([int(v in positive) for v in range(1,target.size+1)],dtype=np.uint8).reshape(target.shape)
    forward=step(board,boundary);independent=scalar_forward(board,boundary)
    assert np.array_equal(forward,target) and np.array_equal(independent,target)
    result.update(predecessor=board.tolist(),forward=forward.tolist(),wrong_cells=0,valid=True)
   result['total_seconds']=time.perf_counter()-start
  pipe.send(result)
 except Exception as exc:pipe.send(dict(status='ERROR',error=repr(exc)))
 finally:pipe.close()

def check_encoding():
 from gol.sat_encoding import encode_predecessor
 rng=np.random.default_rng(42)
 for n in (3,4,5):
  for boundary in Boundary:
   for _ in range(3):
    board=rng.integers(0,2,(n,n),dtype=np.uint8)
    assert encode_rect(board,boundary).clauses==encode_predecessor(board,boundary).clauses
 for shape in ((3,4),(7,17),(7,20)):
  for boundary in Boundary:
   for _ in range(5):
    board=rng.integers(0,2,shape,dtype=np.uint8)
    assert np.array_equal(scalar_forward(board,boundary),step(board,boundary))
 print('Encoding matches existing square encoding in 18 cases. Independent rectangular forward checks: 30.',flush=True)

def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--output-dir',type=Path,default=OUT)
 parser.add_argument('--verify-only',action='store_true')
 args=parser.parse_args();check_encoding()
 if args.verify_only:return
 output=args.output_dir
 if output.exists() and any(output.iterdir()):raise FileExistsError('Use a new empty output folder to preserve existing results')
 output.mkdir(parents=True,exist_ok=True)
 manifest=dict(glyphs=GLYPHS,gaps=[2,1],margin=1,conditions=['torus','fixed_live'],timeout_seconds=60,solver='cadical195',attempts_per_case=1,seed=None,platform=platform.platform(),python=platform.python_version(),script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
 (output/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
 ctx=mp.get_context('spawn')
 for gap in (2,1):
  target=target_board(gap)
  for condition in manifest['conditions']:
   filename=output/f'gap{gap}_{condition}.json'
   if filename.exists():raise FileExistsError(filename)
   parent,child=ctx.Pipe(False);p=ctx.Process(target=worker,args=(target,condition,child));start=time.perf_counter();p.start();child.close()
   if parent.poll(60):
    try:result=parent.recv()
    except EOFError:result=dict(status='ERROR',error='Worker exited without result')
   else:result=dict(status='TIMEOUT')
   if p.is_alive():p.join(.5)
   if p.is_alive():p.terminate()
   p.join();parent.close()
   result.update(gap=gap,margin=1,condition=condition,shape=list(target.shape),target=target.tolist(),wall_seconds=time.perf_counter()-start,attempt=1)
   filename.write_text(json.dumps(result,indent=2),encoding='utf8')
   print(filename.name,result['status'],result.get('total_seconds'),flush=True)

if __name__=='__main__':main()
