"""Recheck paired target outcomes and aggregate by number of boards and cells."""
import json,csv
from pathlib import Path
import numpy as np
from experiment_data import CONDITIONS, file_sha256, save_json
from gol.core import step_batch
from run_hslu_cases import scalar_forward,target_board
import matplotlib.pyplot as plt
import matplotlib as mpl
base=Path(__file__).resolve().parent/'auswertungen/cnn'
out=base/'single_C_32396_seed42'
B=base/'mixed_B_8099_seed42'
D=base/'mixed_leaky_seed42'
def read(path):return json.loads(path.read_text(encoding='utf8'))
def write(name,rows):
    with (out/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0],delimiter=';')
        w.writeheader()
        w.writerows(rows)
stages=['CNN','+ Zellkorrektur','+ lokale SAT-Reparatur']
groups=[]
hslu=[]
epochs=[]
old=list(csv.DictReader((B/'gruppen.csv').open(encoding='utf-8-sig'),delimiter=';'))
for n in (5,10,15,20):
    for c,b in CONDITIONS.items():
        folder=out/f'N{n}'/c
        cfg=read(folder/'config.json')
        summary=read(folder/'training_summary.json')
        history=read(folder/'history.json')
        assert summary['best_epoch']==max(history,key=lambda r:(r['valid_boards'],-r['mean_wrong_target_cells'],-r['validation_loss']))['epoch']
        assert cfg['code_sha256']==file_sha256(base.parents[1]/'train_control_C.py')
        epochs.append(dict(n=n,rand=c,**summary))
        for h in read(folder/'hslu.json'):
            assert h['checkpoint']==file_sha256(folder/'best.pt')
            t=target_board(h['gap'])
            np.testing.assert_array_equal(t,h['target'])
            r=h['repair']
            boards=[h['cnn'],r.get('pre_sat_candidate',h['cnn']),r['predecessor']]
            err=[int((scalar_forward(np.array(x),b)!=t).sum()) for x in boards]
            assert err==h['wrong']
            hslu.append(dict(n=n,rand=c,abstand=h['gap'],cnn=err[0],zellkorrektur=err[1],lokal=err[2]))
        refs=[r for r in old if int(r['n'])==n and r['rand']==c]
        with np.load(folder/f'N{n}.npz') as z:
            x=z['X'];ids=z['target_id']
        for method,path in [('B',B/c),('C',folder),('D',D/c)]:
            with np.load(path/f'N{n}.npz') as raw,np.load(path/f'N{n}_repairs.npz') as rep:
                for d in [raw,rep]:np.testing.assert_array_equal(ids,d['target_id'])
                np.testing.assert_array_equal(x,raw['X'])
                assert not np.isin(rep['status'],['TIMEOUT','ERROR','']).any()
                for i,pred in enumerate([raw['predecessor'],rep['greedy'],rep['local']]):
                    err=(step_batch(pred,b)!=x).sum((1,2))
                    np.testing.assert_array_equal(err,rep['wrong'][i])
                    if method=='C':
                        refs[i]['C']=int((err==0).sum())
                        refs[i]['fehler_C']=int(err.sum())
                    else:
                        assert int(refs[i][method])==(err==0).sum() and int(refs[i]['fehler_'+method])==err.sum()
        for i,r in enumerate(refs):
            assert int(r['bretter'])==len(x) and int(r['zellen'])==x.size
            for m in 'ABCD':
                groups.append(dict(n=n,rand=c,stufe=stages[i],variante=m,bretter=len(x),gueltig=int(r[m]),zellen=x.size,fehler=int(r['fehler_'+m])))
write('gruppen.csv',groups)
write('hslu.csv',hslu)
all_cases=[]
for m in 'ABCD':
    if m=='C':
        cases=hslu
    elif m=='A':
        with (base.parent/'hslu_cnn_20261212/vergleich.csv').open(encoding='utf-8-sig') as f:
            cases=[dict(n=r[0],rand=r[1],abstand=r[2],cnn=r[4],zellkorrektur=r[5],lokal=r[6]) for r in list(csv.reader(f,delimiter=';'))[1:]]
    else:
        with ((B if m=='B' else D)/'hslu.csv').open(encoding='utf-8-sig') as f:
            cases=[dict(n='gemischt',**r) for r in csv.DictReader(f,delimiter=';')]
    assert len(cases)==(16 if m in 'AC' else 4)
    all_cases.extend(dict(variante=m,**r) for r in cases)
write('hslu_ABCD.csv',all_cases)
write('training.csv',epochs)
totals=[]
scopes={'Alle':lambda r:True,'Ohne 5×5':lambda r:r['n']>5,'Nur 5×5':lambda r:r['n']==5,
        'Torus':lambda r:r['rand']=='torus','Fixed Live':lambda r:r['rand']=='fixed_live'}
for scope,keep in scopes.items():
    for stage in stages:
        for method in 'ABCD':
            rows=[r for r in groups if keep(r) and r['stufe']==stage and r['variante']==method]
            d={k:sum(r[k] for r in rows) for k in ('bretter','gueltig','zellen','fehler')}
            totals.append(dict(gruppe=scope,stufe=stage,variante=method,**d,quote=100*d['gueltig']/d['bretter'],zellgenauigkeit=100*(1-d['fehler']/d['zellen'])))
        print(scope,stage,[(t['gueltig'],round(t['quote'],2),round(t['zellgenauigkeit'],2)) for t in totals[-4:]])
assert [r['gueltig'] for r in totals[:12] if r['variante']=='A']==[6627,8927,13764]
write('vergleich.csv',totals)
save_json(out/'vergleich.json',totals)
print(hslu)
mpl.rcParams['font.family']='DejaVu Sans'
colors=['#657487','#c76127','#00766f','#524a94']
labels=['A   Einzeln  ·  8’099','B   Gemischt  ·  8’099','C   Einzeln  ·  32’396','D   Gemischt  ·  32’396']
def plot(selection,title,file):
    fig,axes=plt.subplots(1,3,figsize=(14,1.05*len(selection)+2.55),sharey=True)
    fig.subplots_adjust(left=.13,right=.975,top=1-1.26/fig.get_figheight(),bottom=.77/fig.get_figheight(),wspace=.12)
    fig.text(.026,1-.37/fig.get_figheight(),title,fontsize=18,weight='bold',color='#173851')
    fig.text(.026,1-.69/fig.get_figheight(),'Vollständig gültige Vorgänger in Prozent   ·   Trainingsbeispiele je Modell   ·   Seed 42',fontsize=11)
    for i,ax in enumerate(axes):
        for m,method in enumerate('ABCD'):
            values=[]
            for rows in selection.values():
                r=next(r for r in rows if r['stufe']==stages[i] and r['variante']==method)
                values.append(100*r['gueltig']/r['bretter'])
            bars=ax.barh(np.arange(len(values))+.2*(m-1.5),values,.174,color=colors[m],label=labels[m])
            ax.bar_label(bars,labels=[f'{v:.2f}'.replace('.',',') for v in values],padding=3,fontsize=9)
        ax.set_yticks(np.arange(len(selection)),list(selection))
        ax.set_xlim(0,106 if len(selection)>3 else 86)
        ax.set_ylim(len(selection)-.5,-.5)
        ax.set_title(stages[i],weight='bold',pad=9)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#e4ebee')
        for k in range(len(selection)-1):ax.axhline(k+.5,color='#ccd6df',lw=.65)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',frameon=False,ncol=4,fontsize=11)
    fig.savefig(out/file,dpi=135)
    plt.close(fig)
plot({s+'\n'+f"{totals[i*12]['bretter']:,}".replace(',','’')+' Bretter':[r for r in totals if r['gruppe']==s] for i,s in enumerate(list(scopes)[:3])},'Trainingsvergleich mit und ohne 5×5-Bretter','vergleich.png')
plot({('Torus' if c=='torus' else 'Fixed Live')+f'  {n}×{n}':[r for r in groups if r['rand']==c and r['n']==n] for c in CONDITIONS for n in (5,10,15,20)},'Lösungsquote nach Brettgrösse und Randbedingung','gruppen.png')
