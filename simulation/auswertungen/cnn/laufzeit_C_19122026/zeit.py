"""Laufzeitnachmessung der acht Einzelmodelle, 32'396 Trainingspaare (Seed 42).
Start aus WIPRO mit simulation/.venv-cnn/Scripts/python.exe -B .../zeit.py.
Schreibt nur CSV-Dateien neben dieses Skript. Keine Gewichtsanpassung.
"""
from pathlib import Path
import sys, time, csv, json
import numpy as np
from concurrent.futures import ThreadPoolExecutor
out=Path(__file__).resolve().parent
root=next(p for p in out.parents if (p/'simulation'/'run_cnn.py').exists())/'simulation'
sys.path.insert(0,str(root))
from gol.core import step_batch
from experiment_data import CONDITIONS
from local_repair_worker import RepairWorker
base=root/'auswertungen/cnn'
cm=base/'single_C_32396_seed42'
def data():
 for n in (5,10,15,20):
  for c in ('torus','fixed_live'):
   p=cm/f'N{n}'/c
   with np.load(p/f'N{n}.npz') as d,np.load(p/f'N{n}_repairs.npz') as e:
    np.testing.assert_array_equal(d['target_id'],e['target_id'])
    yield n,c,p,d['target_id'],d['X'],d['predecessor'],e['greedy'],e['local']
def table(stage,rows):
 with (out/(stage+'.csv')).open('w',encoding='utf-8-sig',newline='')as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
def inference():
 import torch
 from gol.cnn import ReverseCNN,probabilities
 from run_cnn import errors
 torch.set_num_threads(4)
 rows=[]
 for n,c,p,ids,X,pred,greedy,local in data():
  model=ReverseCNN(c,activation='leaky_relu')
  model.load_state_dict(torch.load(p/'best.pt',map_location='cpu',weights_only=True)['state_dict'])
  probabilities(model,X[:1],1,'cpu')
  dif=0
  for k,(target,expected) in enumerate(zip(X,pred)):
   start=time.perf_counter()
   v=(probabilities(model,target[None],1,'cpu')>=.5).astype(np.uint8)
   wrong=int(errors(v,target[None],c)[0])
   seconds=time.perf_counter()-start
   dif+=int(not np.array_equal(v[0],expected))
   rows.append(dict(n=n,condition=c,id=str(ids[k]),cnn_s=seconds,wrong=wrong))
  print('CNN',n,c,len(ids),'abweichende Vorschläge',dif,flush=True)
  assert dif==0
 table('cnn',rows)
def repair(stage):
 rows=[]
 for n,c,p,ids,X,pred,greedy,local in data():
  expected=greedy if stage=='greedy' else local
  def measure(slot):
   worker=RepairWorker(stage)
   result=[]
   try:
    for i in range(slot,len(ids),10):
     r=worker.measure(X[i],pred[i],c,60,(1,2,3))
     assert r['status'] not in ('TIMEOUT','ERROR'),r['status']
     assert not any(a['global_scope']for a in r['attempts'])
     assert np.array_equal(r['predecessor'],expected[i]), (n,c,i)
     if stage=='greedy_local':assert np.array_equal(r.get('pre_sat_candidate',pred[i]),greedy[i])
     result.append(dict(n=n,condition=c,id=str(ids[i]),repair_s=r['total_seconds'],wrong=r['wrong_after'],status=r['status']))
   finally:worker.close()
   return result
  with ThreadPoolExecutor(10)as pool:
   info=[a for grp in pool.map(measure,range(10))for a in grp]
  print(stage,n,c,len(ids),'gültig',sum(r['wrong']==0 for r in info),'ms',round(np.mean([r['repair_s']for r in info])*1000,4),flush=True)
  rows.extend(info)
 table(stage,rows)
if __name__=='__main__':
 for s in ('cnn','greedy','greedy_local'):
  if (out/(s+'.csv')).exists():continue
  if s=='cnn':inference()
  else:repair(s)

