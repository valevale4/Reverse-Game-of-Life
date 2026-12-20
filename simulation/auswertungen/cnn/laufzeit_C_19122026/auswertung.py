from pathlib import Path
import numpy as np,csv,statistics,json
from collections import Counter
T=Path(__file__).resolve().parent
base=next(p for p in T.parents if (p/'simulation'/'run_cnn.py').exists())/'simulation/auswertungen/cnn'
C=base/'single_C_32396_seed42'
def load(fn,sat=False):
 d={}
 # Die grosse Originaltabelle liegt in der Abgabe verlustfrei komprimiert vor.
 import gzip
 source = fn.open(encoding='utf-8-sig') if fn.exists() else gzip.open(str(fn)+'.gz','rt',encoding='utf-8-sig')
 with source as f:
  for r in csv.DictReader(f):
   if sat and not r['variant'].startswith('SAT allein'):continue
   k=int(r['n']),r['condition'],r['target_id'if sat else 'id']
   assert k not in d;d[k]=r
 assert len(d)==25020
 return d
a,g,l=[load(T/(n+'.csv')) for n in ('cnn','greedy','greedy_local')]
s=load(base/'leaky_repair_final_seed42/paired.csv',True)
assert a.keys()==g.keys()==l.keys()==s.keys()
def fw(v,c):
 n=v.shape[1]
 pad=np.pad(v.astype(np.int16),((0,0),(1,1),(1,1)),mode='wrap') if c=='torus' else np.pad(v.astype(np.int16),((0,0),(1,1),(1,1)),constant_values=1)
 count=sum(pad[:,i:i+n,j:j+n] for i in range(3)for j in range(3)if(i,j)!=(1,1))
 return (count==3)|((v==1)&(count==2))
groups=[];grp=Counter()
for n in (5,10,15,20):
 for c in ('torus','fixed_live'):
  p=C/f'N{n}'/c
  with np.load(p/f'N{n}.npz')as d,np.load(p/f'N{n}_repairs.npz')as r:
   y=d['X'];keys=[(n,c,str(i))for i in d['target_id']]
   for stage,z,t in zip(['cnn','greedy','local'],[d['predecessor'],r['greedy'],r['local']],[a,g,l]):
    err=(fw(z,c)!=y).sum((1,2))
    np.testing.assert_array_equal(err,[int(t[k]['wrong'])for k in keys])
   for k in keys:
    w=int(a[k]['wrong'])
    bucket=0 if w==0 else 1 if w==1 else 2 if w<=5 else 6
    for ix,val in enumerate([True,int(g[k]['wrong'])==0,int(l[k]['wrong'])==0,s[k]['valid']=='True']):grp[bucket,ix]+=int(val)
   for t in (a,g,l,s):
    times=[float(s[k]['seconds']) if t is s else float(a[k]['cnn_s'])+float(t[k].get('repair_s',0))for k in keys]
    valid=sum(s[k]['valid']=='True' if t is s else int(t[k]['wrong'])==0 for k in keys)
    wrong=sum(int(t[k]['wrong'])for k in keys)if t is not s else None
    groups.append(dict(n=n,condition=c,variant='cnn' if t is a else 'greedy' if t is g else 'local' if t is l else 'sat',boards=len(keys),valid=valid,validity=valid/len(keys),target_cell_accuracy=1-wrong/y.size if wrong is not None else None,mean_seconds=statistics.mean(times)))
print('SAT',Counter(q['status']for q in s.values()),'overlap',sum(int(l[k]['wrong'])==0 and s[k]['valid']=='False' for k in s))
for i in (0,1,2,6):print(i,[grp[i,j]for j in range(4)])
out={}
for n in (0,5,10,15,20):
 keys=[k for k in a if k[0]==n or not n]
 for j,t in enumerate((a,g,l,s)):
  times=[float(s[k]['seconds']) if t is s else float(a[k]['cnn_s'])+float(t[k].get('repair_s',0))for k in keys]
  valid=sum(s[k]['valid']=='True' if t is s else int(t[k]['wrong'])==0 for k in keys)
  acc=100-100*sum(int(t[k]['wrong'])for k in keys)/sum(k[0]**2 for k in keys)if t is not s else None
  out[n,j]=[valid,round(valid*100/len(keys),3),round(acc,4) if acc else None,round(statistics.mean(times)*1000,4),round(statistics.median(times)*1000,4)]
  if n in (0,5,20):print(n,j,out[n,j])
print('20',[(r['condition'],r['variant'],round(r['validity']*100,2),round(r['mean_seconds']*1000,3))for r in groups if r['n']==20])
(T/'auswertung.json').write_text(json.dumps(dict(groups=groups,all={str(k):v for k,v in out.items()},fehler={str(i):[grp[i,j] for j in range(4)] for i in(0,1,2,6)}),indent=2),encoding='utf8')

