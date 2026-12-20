from density_controls_C import ROOT,OUT,CONDITIONS,json,np,csv,dest,step_batch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def write(name,rows):
    with (dest/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f,delimiter=';')
        w.writerows(rows)
blocks=[]
for n in [5,10,15,20]:
    for c,b in CONDITIONS.items():
        p=ROOT.parent/f'N{n}'/c
        with np.load(p/f'N{n}.npz') as raw,np.load(p/f'N{n}_repairs.npz') as r:
            x=raw['X']
            np.testing.assert_array_equal(raw['target_id'],r['target_id'])
            e=np.stack([(step_batch(z,b)!=x).sum((1,2)) for z in [raw['predecessor'],r['greedy'],r['local']]])
            np.testing.assert_array_equal(e,r['wrong'])
            bins=np.minimum(4,x.sum((1,2))*10//(n*n))
            blocks.append((n,c,bins,e))
assert sum(len(k) for n,c,k,e in blocks)==25020
assert sum((e==0).sum(1) for n,c,k,e in blocks).tolist()==[8400,9911,14445]
labels=['0–<10','10–<20','20–<30','30–<40','≥40']
stages=['CNN','+ Zellkorrektur','+ lokale SAT-Reparatur']
colors=['#31548b','#be5c21','#008272']
rows=[['Grösse','Rand','Zieldichte in %','Bretter','Verfahren','gültig','gültig %','richtige Zielzellen %']]
def stats(name,rand,group):
    vals=[]
    for i,l in enumerate(labels):
        errors=np.concatenate([e[:,k==i] for n,c,k,e in group],axis=1)
        total=sum(n*n*int((k==i).sum()) for n,c,k,e in group)
        count=errors.shape[1]
        rates=[]
        for j,s in enumerate(stages):
            v=int((errors[j]==0).sum())
            rates.append(100*v/count if count else np.nan)
            rows.append([name,rand,l,count,s,v,round(rates[-1],3) if count else '',round(100*(1-errors[j].sum()/total),3) if count else ''])
        vals.append(rates)
        if rand=='beide': print(name,i,count,np.round(rates,2))
    return np.array(vals)
stats('alle','beide',blocks)
stats('10 bis 20','beide',blocks[2:])
fig,axs=plt.subplots(2,4,figsize=(14,7),sharey=True)
for n,c,k,e in blocks:
    a=stats(n,c,[(n,c,k,e)])
    ax=axs[int(c=='fixed_live'),n//5-1]
    for j in range(3):
        ax.plot(range(5),a[:,j],color=colors[j],marker='o',ms=4,lw=2,label=stages[j])
    ax.set_title(('Torus' if c=='torus' else 'Fixed Live')+f'   {n}×{n}',loc='left',weight='bold')
    ax.set_xticks(range(5),[f'{v}\n({int((k==i).sum())})' for i,v in enumerate(labels)],fontsize=8)
    ax.set_yticks([0,25,50,75,100])
    ax.grid(axis='y',alpha=.24)
    ax.spines[['top','right','left']].set_visible(False)
    ax.tick_params(length=0,pad=6)
    if n==5:ax.set_ylabel('Gültige Vorgänger (%)')
fig.subplots_adjust(top=.81,bottom=.14,left=.055,right=.985,hspace=.5,wspace=.15)
fig.text(.02,.93,'Wie oft findet Variante C einen gültigen Vorgänger?',fontsize=19,weight='bold',color='#15384b')
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.013,.92),ncol=3,frameon=False)
fig.text(.02,.024,'Anteil lebender Zielzellen in %   •   Anzahl Testbretter in Klammern   •   Kleine Gruppen, insbesondere ab 40 %, vorsichtig interpretieren.')
fig.savefig(dest/'dichte.png',dpi=160)
write('dichte.csv',rows)
comp=[['Rand','Abstand Buchstaben','Randabstand','Brett','Zieldichte %','Stufe','HSLU gültig','Kontrollen gültig von 100']]
arr=[]
for d in json.loads((OUT/'faelle.json').read_text()):
    c=d['condition'];b=CONDITIONS[c]
    h,w=np.shape(d['target'])
    with np.load(dest/f'{c}_{h}x{w}.npz') as z:
        x=z['X']
        assert len(x)==len(set(t.tobytes() for t in x))==100 and (x.sum((1,2))==40).all()
        np.testing.assert_array_equal(step_batch(z['source'],b),x)
        ok=np.stack([(step_batch(z[key],b)==x).all((1,2)) for key in ['cnn','greedy','local']])
        np.testing.assert_array_equal(ok,z['wrong']==0)
        hit=(np.array(d['wrong'])==0).astype(int)
        arr.append([d['margin'],*hit,*ok.sum(1)])
        for j,s in enumerate(stages):
            comp.append([c,d['gap'],d['margin'],f'{h}x{w}',round(4000/(h*w),2),s,hit[j],ok[j].sum()])
write('hslu_kontrollen.csv',comp)
a=np.array(arr)
for i in range(5):print(i,a[(a[:,0]==i) if i else slice(None)].sum(0))

