from evaluate_C_margins import OUT, json, np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
data=json.loads((OUT/'faelle.json').read_text())
fig,axs=plt.subplots(1,2,figsize=(10,5.4))
for ax,c,title in zip(axs,['torus','fixed_live'],['Torus','Fixed Live']):
    ds=[d for d in data if d['condition']==c]
    a=np.array([d['wrong'] for d in ds])
    ax.imshow(a,cmap=ListedColormap(['#08776e','#fdf0d3','#ffddab','#ffce98','#fba57a','#ef8969','#ee7256']),vmin=0,vmax=6,aspect='auto')
    for (i,j),v in np.ndenumerate(a):
        ax.text(j,i,str(v),ha='center',va='center',color='white' if v==0 else '#202d40',weight='bold')
    ax.set_title(title,fontsize=15,weight='bold',pad=16)
    ax.set_xticks(range(3),['CNN','+ Zellkorrektur','+ lokale SAT'])
    ax.xaxis.tick_top()
    ax.set_yticks(range(8),[f"{d['gap']}   /   {d['margin']}     {len(d['target'])}×{len(d['target'][0])}" for d in ds])
    ax.tick_params(length=0,labelsize=9)
    ax.axhline(3.5,color='white',lw=4)
    for s in ax.spines.values():s.set_visible(False)
fig.subplots_adjust(left=.115,right=.98,bottom=.13,top=.75,wspace=.36)
fig.text(.02,.93,'HSLU   |   Falsche Zielzellen nach einem Life-Schritt',weight='bold',fontsize=16,color='#15384b')
fig.text(.02,.04,'Zeilen: Buchstabenabstand / Randabstand und Brettgrösse     •     Grün = vollständig gelöst     •     Variante C, Training auf 20×20',fontsize=10)
fig.savefig(OUT/'vergleich.png',dpi=180)
plt.close()
d=data[5]
assert d['wrong']==[1,1,0] and d['condition']=='torus'
fig,axs=plt.subplots(2,2,figsize=(10,5.9))
t=np.array(d['target'])
for ax,b,title in zip(axs.flat,[d['cnn'],d['forward'][0],d['repair']['predecessor'],d['forward'][2]],['Vorschlag des CNN','Nach einem Schritt – 1 falsche Zielzelle','Vorgänger nach lokaler SAT-Reparatur','Nach einem Schritt – alle 171 Zielzellen richtig']):
    ax.imshow(b,cmap=ListedColormap(['white','#133951']),vmin=0,vmax=1)
    ax.set_xticks(np.arange(20)-.5)
    ax.set_yticks(np.arange(10)-.5)
    ax.tick_params(length=0,labelbottom=False,labelleft=False)
    ax.grid(color='#acbdca',lw=.5)
    ax.set_title(title,loc='left',fontsize=11)
for y,x in np.argwhere(t!=d['forward'][0]):
    axs[0,1].add_patch(plt.Rectangle((x-.5,y-.5),1,1,fill=False,edgecolor='#e54919',lw=2.5,zorder=5))
fig.subplots_adjust(left=.025,right=.975,bottom=.04,top=.86,hspace=.29,wspace=.1)
fig.text(.025,.94,'Torus   |   9×19 mit einer leeren Spalte zwischen den Buchstaben und zwei Zellen Rand',fontsize=13,weight='bold',color='#15384b')
fig.savefig(OUT/'torus_9x19.png',dpi=180)
print([(d['condition'],d['gap'],d['margin'],len(d['repair']['attempts'])) for d in data])
