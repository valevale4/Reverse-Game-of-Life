import matplotlib.pyplot as plt, numpy as np,csv
from pathlib import Path
P=Path('auswertungen/cnn/single_C_32396_seed42')
D=P/'dichte_C'
def read(p):return list(csv.reader(p.open(encoding='utf-8-sig'),delimiter=';'))[1:]
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.axisbelow':True})
cols=['#234e79','#c15a20','#008077','#785299']
lab=['0–<10','10–<20','20–<30','30–<40','≥40']
fig,axs=plt.subplots(1,2,figsize=(8,3.9),sharey=True)
for ax,c,l in zip(axs,['torus','fixed_live'],['Torus','Fixed Live']):
 for n,col in zip(['5','10','15','20'],cols):
    rows=[r for r in read(D/'sat_zeiten.csv') if r[:2]==[n,c]]
    ax.plot(range(5),[float(r[7]) for r in rows],color=col,label=n+'×'+n,marker='o',ms=5)
 ax.set_yscale('log')
 ax.set_yticks([10,100,1000,10000],['10','100','1’000','10’000'])
 ax.set_ylim(5,35000)
 ax.grid(axis='y',color='#d2dce1')
 ax.set_xticks(range(5),lab,fontsize=9)
 ax.set_title(l,weight='bold')
 ax.tick_params(length=0,pad=5)
axs[0].set_ylabel('Median der Gesamtzeit (ms)')
fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False)
fig.subplots_adjust(left=.113,right=.97,top=.8,bottom=.2)
fig.text(.5,.02,'Anteil lebender Zielzellen (%)',ha='center')
fig.savefig(D/'sat.png',dpi=260)
fig,ax=plt.subplots(figsize=(8,3.3))
rows=read(D/'hslu_kontrollen.csv')
for i,(ix,label) in enumerate([(6,'HSLU'),(7,'Zufällige Kontrollbretter')]):
 y=[sum(float(r[ix]) for r in rows if r[2]==str(m) and 'SAT' in r[5])/4*(100 if ix==6 else 1) for m in range(1,5)]
 rect=ax.bar(np.arange(4)+.36*(i-.5),y,.34,color=cols[2*i],label=label)
 ax.bar_label(rect,labels=[('%g'%v).replace('.',',')+' %' for v in y],padding=3)
ax.set_ylim(0,119);ax.set_yticks([]);ax.set_xticks(range(4),['1 Zelle','2 Zellen','3 Zellen','4 Zellen'])
ax.set_xlabel('Randabstand des Schriftzugs')
ax.legend(loc='upper left',frameon=False)
fig.tight_layout()
fig.savefig(D/'kontrollen.png',dpi=240)
