from pathlib import Path
import csv,json
import numpy as np
from gol.core import step_batch
from experiment_data import CONDITIONS,save_json
from run_hslu_cases import target_board,scalar_forward
import matplotlib.pyplot as plt
base=Path(__file__).resolve().parent/'auswertungen/cnn'
B=base/'mixed_B_8099_seed42'
D=base/'mixed_leaky_seed42'
def read(p):return json.loads(p.read_text())
def write(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys(),delimiter=';')
        w.writeheader()
        w.writerows(rows)
old=list(csv.DictReader((D/'gruppen.csv').open(encoding='utf-8-sig'),delimiter=';'))
rows=[]
hslu=[]
for c,b in CONDITIONS.items():
    cfg=read(B/c/'config.json')
    ref=read(D/c/'config.json')
    for key in ['sources','seed','activation','negative_slope','binary_weight','width','depth','batch_size','lr','torch','device','selection']:
        assert cfg[key]==ref[key]
    assert cfg['updates_per_epoch']==64 and cfg['examples']==8099
    print(c,read(B/c/'training_summary.json'))
    for h in read(B/c/'hslu.json'):
        t=target_board(h['gap'])
        np.testing.assert_array_equal(h['target'],t)
        boards=[h['cnn'],h['repair'].get('pre_sat_candidate',h['cnn']),h['repair']['predecessor']]
        err=[int((scalar_forward(np.array(x),b)!=t).sum()) for x in boards]
        assert err==h['wrong']
        hslu.append(dict(rand=c,abstand=h['gap'],cnn=err[0],zellkorrektur=err[1],lokal=err[2]))
    for n in (5,10,15,20):
        indices=np.load(B/c/f'N{n}_train_indices.npy')
        assert len(indices)==len(set(indices))==cfg['counts'][str(n)]['train']
        with np.load(B/c/f'N{n}.npz') as raw,np.load(B/c/f'N{n}_repairs.npz') as rep,np.load(D/c/f'N{n}.npz') as refdata:
            for other in [rep,refdata]:np.testing.assert_array_equal(raw['target_id'],other['target_id'])
            x=raw['X']
            np.testing.assert_array_equal(x,refdata['X'])
            assert not np.isin(rep['status'],['TIMEOUT','ERROR']).any()
            group=[r for r in old if int(r['n'])==n and r['rand']==c]
            for i,p in enumerate([raw['predecessor'],rep['greedy'],rep['local']]):
                e=(step_batch(p,b)!=x).sum((1,2))
                np.testing.assert_array_equal(e,rep['wrong'][i])
                r=group[i]
                assert int(r['bretter'])==len(x) and int(r['zellen'])==x.size
                rows.append(dict(rand=c,n=n,stufe=r['variante'],bretter=len(x),zellen=x.size,
                    A=int(r['einzeln']),B=int((e==0).sum()),D=int(r['gemeinsam']),
                    fehler_A=int(r['fehler_einzeln']),fehler_B=int(e.sum()),fehler_D=int(r['fehler_gemeinsam'])))
write(B/'gruppen.csv',rows)
write(B/'hslu.csv',hslu)
print(hslu)
summary=[]
for scope in ['gesamt','ohne5','torus','fixed_live']:
    for i in range(3):
        group=[r for r in rows[i::3] if scope=='gesamt' or scope==r['rand'] or (scope=='ohne5' and r['n']!=5)]
        total=sum(r['bretter'] for r in group)
        if scope=='gesamt':assert total==25020
        for method in 'ABD':
            valid=sum(r[method] for r in group)
            accuracy=1-sum(r['fehler_'+method] for r in group)/sum(r['zellen'] for r in group)
            summary.append(dict(gruppe=scope,stufe=group[0]['stufe'],training=method,anzahl=total,gueltig=valid,quote=100*valid/total,zellgenauigkeit=100*accuracy))
        print(scope,i,[(r['gueltig'],round(r['quote'],2),round(r['zellgenauigkeit'],2)) for r in summary[-3:]])
write(B/'vergleich.csv',summary)
fig,axes=plt.subplots(1,3,figsize=(14,6),sharey=True)
fig.subplots_adjust(left=.115,right=.98,top=.78,bottom=.15,wspace=.13)
fig.text(.024,.92,'Gültige Vorgänger auf 25’020 identischen Zielbrettern',fontsize=19,weight='bold',color='#173851')
fig.text(.024,.85,'Trainingsbeispiele je Modell und Epoche  ·  Leaky ReLU, Seed 42  ·  Anteile in Prozent',fontsize=12)
for i,ax in enumerate(axes):
    group=rows[i::3]
    y=np.arange(8)
    for k,dy,color,label in [('A',-.24,'#596d85','A   Einzeln  ·  8’099'),('B',0,'#b94f12','B   Gemischt  ·  8’099'),('D',.24,'#00756a','D   Gemischt  ·  32’396')]:
        vals=[100*r[k]/r['bretter'] for r in group]
        bars=ax.barh(y+dy,vals,.215,color=color,label=label)
        ax.bar_label(bars,labels=[f'{v:.1f}'.replace('.',',') for v in vals],padding=3,fontsize=9)
    ax.axhline(3.5,color='#bbc6cc',lw=1)
    ax.set_yticks(y,[('Torus' if r['rand']=='torus' else 'Fixed Live')+f"  {r['n']}×{r['n']}" for r in group])
    ax.set_xlim(0,103)
    ax.set_ylim(7.55,-.55)
    ax.set_title(group[0]['stufe'],weight='bold',pad=12)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#e4ebee')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',frameon=False,ncol=3,fontsize=11)
fig.savefig(B/'vergleich.png',dpi=125)
