from pathlib import Path
import json, csv, hashlib
import numpy as np
from gol.core import Boundary, step
from run_hslu_cases import scalar_forward, target_board
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

root = Path(__file__).resolve().parent / 'auswertungen/hslu_cnn_20261212'
sizes = [5, 10, 15, 20]
cases = [('torus', 2), ('torus', 1), ('fixed_live', 2), ('fixed_live', 1)]
errors = np.zeros((3, 4, 4), dtype=int)
rows = []
settings = None
for i, n in enumerate(sizes):
    folder = root / f'N{n}'
    m = json.loads((folder/'manifest.json').read_text())
    assert m.pop('model_size') == n
    checkpoints = m.pop('checkpoints')
    for condition, info in checkpoints.items():
        path = root.parent / f'cnn/results_cnn_leaky_seed42/N{n}/{condition}/best.pt'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == info['sha256']
    if settings is None:
        settings = m
    assert settings == m and not m['global_fallback']
    for j, (condition, gap) in enumerate(cases):
        d = json.loads((folder/f'gap{gap}_{condition}.json').read_text())
        assert (d['model_size'], d['condition'], d['gap']) == (n, condition, gap)
        b = Boundary.WRAP if condition == 'torus' else Boundary.FIXED_ONES
        target = target_board(gap)
        np.testing.assert_array_equal(target, d['target'])
        candidate = np.array(d['candidate'], dtype=np.uint8)
        np.testing.assert_array_equal(candidate, np.array(d['probabilities']) >= .5)
        a, z = [d['repairs'][key] for key in ('greedy','greedy_local')]
        assert a['predecessor'] == z['pre_sat_candidate']
        assert a['greedy_flips'] == z['greedy_flips']
        assert all(not x['global_scope'] and x['free_cells'] <= target.size/2 for x in z['attempts'])
        for k, board in enumerate([candidate, a['predecessor'], z['predecessor']]):
            board = np.asarray(board, dtype=np.uint8)
            f = scalar_forward(board, b)
            np.testing.assert_array_equal(f, step(board, b))
            errors[k,i,j] = np.count_nonzero(f != target)
            if k:
                result = (a,z)[k-1]
                np.testing.assert_array_equal(result['forward'], f)
                assert result['wrong_after'] == errors[k,i,j] and result['valid'] == (errors[k,i,j] == 0)
            else:
                assert d['cnn_wrong'] == errors[k,i,j]
        rows.append([n,condition,gap,target.size,*errors[:,i,j],len(a['greedy_flips']),z['status'],','.join(str(x['radius']) for x in z['attempts'])])
print(errors.sum(axis=2))
print([r for r in rows if r[6]==0])
with (root/'vergleich.csv').open('w',encoding='utf-8-sig',newline='') as file:
    writer = csv.writer(file,delimiter=';')
    writer.writerow(['Training N','Rand','Abstand','Zielzellen','Fehler CNN','Fehler Zellkorrektur','Fehler nach lokaler SAT-Reparatur','Zelländerungen','Status lokal','Geprüfte Radien'])
    writer.writerows(rows)
fig, axes = plt.subplots(1,3,figsize=(13,4.3))
fig.subplots_adjust(left=.085,right=.985,top=.74,bottom=.19,wspace=.16)
fig.text(.02,.91,'HSLU  |  Falsche Zielzellen nach einem Life-Schritt',fontsize=18,weight='bold',color='#183944')
fig.text(.02,.825,'Je Zeile eine Trainingsgrösse. Beide Reparaturvarianten nutzen denselben CNN-Vorschlag pro Ziel.',fontsize=11)
for k,ax in enumerate(axes):
    ax.imshow(np.where(errors[k]==0,0,np.where(errors[k]<=3,1,np.where(errors[k]<=9,2,3))),cmap=ListedColormap(['#09685e','#edf4f4','#fae2cb','#e89d70']),vmin=0,vmax=3,aspect='auto')
    ax.set_title(['Leaky ReLU','Mit Zellkorrektur','Zusätzlich lokale SAT-Reparatur'][k],fontsize=12,weight='bold',pad=10)
    ax.set_xticks(range(4),['Torus\n2','Torus\n1','Fixed Live\n2','Fixed Live\n1'],fontsize=10)
    ax.set_yticks(range(4),[f'{n}×{n}' for n in sizes] if k==0 else ['']*4)
    ax.set_xticks(np.arange(-.5,4),minor=True)
    ax.set_yticks(np.arange(-.5,4),minor=True)
    ax.tick_params(which='both',length=0,pad=6)
    ax.grid(which='minor',color='white',linewidth=2)
    for s in ax.spines.values():s.set_visible(False)
    for (i,j), v in np.ndenumerate(errors[k]):
        ax.text(j,i,str(v),ha='center',va='center',color='white' if v==0 else '#183944',fontsize=14,weight='bold')
fig.text(.02,.025,'0 Fehler = vollständig gültig. Abstand 2 entspricht 7×20 Zellen, Abstand 1 entspricht 7×17 Zellen. Eigene Versuchsdaten.',fontsize=10)
fig.savefig(root/'vergleich.png',dpi=160)
