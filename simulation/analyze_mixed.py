"""Rebuild the paired comparison from saved mixed-size predictions."""
from pathlib import Path
import json,csv
import numpy as np
from gol.core import step_batch
from experiment_data import CONDITIONS,save_json
from run_hslu_cases import scalar_forward,target_board
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

base=Path(__file__).resolve().parent/'auswertungen/cnn'
out=base/'mixed_leaky_seed42'
names=['Leaky ReLU','+ Zellkorrektur','+ lokale SAT-Reparatur']
old=list(csv.DictReader((base/'leaky_repair_final_seed42/gruppen.csv').open(encoding='utf-8-sig')))
rows=[]
hslu=[]
for c,b in CONDITIONS.items():
    folder=out/c
    for h in json.loads((folder/'hslu.json').read_text()):
        t=target_board(h['gap'])
        np.testing.assert_array_equal(t,h['target'])
        r=h['repair']
        boards=[h['cnn'],r.get('pre_sat_candidate',h['cnn']),r['predecessor']]
        assert [int((scalar_forward(np.array(x),b)!=t).sum()) for x in boards]==h['wrong']
        hslu.append(dict(rand=c,abstand=h['gap'],cnn=h['wrong'][0],zellkorrektur=h['wrong'][1],lokal=h['wrong'][2]))
    for n in [5,10,15,20]:
        with np.load(folder/f'N{n}.npz') as raw, np.load(folder/f'N{n}_repairs.npz') as fixed:
            np.testing.assert_array_equal(raw['target_id'],fixed['target_id'])
            x=raw['X']
            group=[v for v in old if v['condition']==c and int(v['n'])==n and 'Leaky' in v['variant']]
            assert len(group)==3 and len(x)==int(group[0]['boards'])
            for i,pred in enumerate([raw['predecessor'],fixed['greedy'],fixed['local']]):
                err=(step_batch(pred,b)!=x).sum((1,2))
                np.testing.assert_array_equal(err,fixed['wrong'][i])
                rows.append(dict(rand=c,n=n,variante=names[i],bretter=len(x),einzeln=int(group[i]['valid']),
                                 gemeinsam=int((err==0).sum()),zellen=x.size,
                                 fehler_einzeln=round(x.size*(1-float(group[i]['target_cell_accuracy']))),
                                 fehler_gemeinsam=int(err.sum())))
for name,data in [('gruppen',rows),('hslu',hslu)]:
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=data[0],delimiter=';')
        w.writeheader()
        w.writerows(data)
print(hslu)
summary=[]
for variant in names:
    a=[v for v in rows if v['variante']==variant]
    sums={k:sum(v[k] for v in a) for k in list(a[0])[3:]}
    assert sums['bretter']==25020
    for method in ('einzeln','gemeinsam'):
        sums['quote_'+method]=100*sums[method]/sums['bretter']
        sums['genauigkeit_'+method]=100*(1-sums['fehler_'+method]/sums['zellen'])
    summary.append(dict(variante=variant,**sums))
    print(variant,sums)
save_json(out/'vergleich.json',summary)
fig,axes=plt.subplots(1,3,figsize=(14,5),sharey=True)
fig.subplots_adjust(left=.11,right=.97,top=.76,bottom=.18,wspace=.12)
fig.text(.02,.92,'Gültige Vorgänger auf denselben 25’020 Zielbrettern',fontsize=19,weight='bold',color='#173851')
fig.text(.02,.84,'Je Randbedingung vier Einzelmodelle oder ein Modell für alle vier Grössen. Angaben in Prozent.',fontsize=12)
for i,ax in enumerate(axes):
    subset=[r for r in rows if r['variante']==names[i]]
    y=np.arange(8)
    for k,offset,color,label in [('einzeln',-.18,'#57738c','Einzelmodelle'),('gemeinsam',.18,'#008274','Gemeinsames Training')]:
        vals=[100*r[k]/r['bretter'] for r in subset]
        bars=ax.barh(y+offset,vals,.32,color=color,label=label)
        ax.bar_label(bars,labels=[f'{v:.1f}'.replace('.',',') for v in vals],fontsize=9,padding=3)
    ax.axhline(3.5,color='#b2c2cb',lw=1)
    ax.set_yticks(y,[('Torus' if r['rand']=='torus' else 'Fixed Live')+f"  {r['n']}×{r['n']}" for r in subset])
    ax.set_xlim(0,100)
    ax.set_ylim(7.6,-.6)
    ax.set_title(names[i],weight='bold',fontsize=12)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#e4ebee')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',frameon=False,ncol=2)
fig.savefig(out/'vergleich.png',dpi=140)
