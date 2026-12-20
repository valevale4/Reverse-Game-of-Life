from density_controls_C import ROOT,CONDITIONS,np,csv,dest
from collections import defaultdict
g=defaultdict(list)
with open(ROOT.parents[2]/'sat/results_sat_measurements_w10/measurements.csv',encoding='utf-8-sig') as f:
    sat={(int(r['n']),r['condition'],r['target_id']):r for r in csv.DictReader(f)}
assert len(sat)==25020
for n in [5,10,15,20]:
    for c in CONDITIONS:
        with np.load(ROOT.parent/f'N{n}'/c/f'N{n}.npz') as z:
            for id,x in zip(z['target_id'],z['X']):
                r=sat.pop((n,c,id))
                assert int(r['target_population'])==int(x.sum())
                g[n,c,min(4,int(x.sum())*10//(n*n))].append(r)
assert not sat
with (dest/'sat_zeiten.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.writer(f,delimiter=';')
    w.writerow(['N','Rand','Dichte ab %','Fälle','Gültig','Timeout','Fehler','Median Gesamt ms','P90 Gesamt ms','Median Suche ms','P90 Suche ms'])
    for (n,c,k),rows in sorted(g.items()):
        ok=[r for r in rows if r['status']=='SAT' and r['forward_validated']=='True']
        ts=sum(r['status']=='TIMEOUT' for r in rows)
        er=sum(r['status']=='ERROR' for r in rows)
        assert len(ok)+ts+er==len(rows)
        times=[round(float(v),2) for field in ['total_seconds','solver_seconds'] for v in np.percentile([1000*float(r[field]) for r in ok],[50,90])]
        w.writerow([n,c,k*10,len(rows),len(ok),ts,er,*times])
        if n>=15:print(n,c,k,len(rows),ts,er,*times)
