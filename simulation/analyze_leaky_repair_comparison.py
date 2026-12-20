"""Full paired comparison: original CNN variants, Leaky-only repairs, historical SAT."""
import argparse,csv,html,json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from experiment_data import CONDITIONS,board_id,file_sha256,save_json
from gol.core import step_batch,step

ROOT=Path(__file__).resolve().parent
CNN=ROOT/'auswertungen/cnn'
MODELS={'CNN BCE / 12':CNN/'testvergleich_seed42/bce_12',
        'CNN Life / 6':CNN/'testvergleich_seed42/life_6',
        'CNN Life / 12 ohne Maske':CNN/'testvergleich_seed42/life_12_ohne_maske',
        'CNN Life / 12 ReLU':CNN/'testvergleich_seed42/life_12',
        'CNN Life / 12 Leaky ReLU':CNN/'testvergleich_leaky_seed42/life_12_leaky'}
LEAKY='CNN Life / 12 Leaky ReLU'
REPAIRS={'Leaky + Zellkorrektur ohne SAT':'greedy',
         'Leaky + Zellkorrektur + lokale SAT-Reparatur':'greedy_local'}
SAT='SAT allein / CaDiCaL 3.0.0 (Bestand)'

def aggregate(rows):
    times=[r['seconds'] for r in rows]
    cell_rows=[r for r in rows if r['wrong'] is not None]
    return dict(boards=len(rows),valid=sum(r['valid'] for r in rows),
        validity=sum(r['valid'] for r in rows)/len(rows),
        target_cell_accuracy=(1-sum(r['wrong'] for r in cell_rows)/sum(r['n']**2 for r in cell_rows)) if len(cell_rows)==len(rows) else None,
        mean_seconds=float(np.mean(times)),median_seconds=float(np.median(times)),p95_seconds=float(np.percentile(times,95)),
        timeouts=sum(r['status']=='TIMEOUT' for r in rows),errors=sum(r['status']=='ERROR' for r in rows),
        statuses=dict(Counter(r['status'] for r in rows)))

def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,default=CNN/'leaky_repair_final_seed42')
    args=p.parse_args();output=args.output_dir.resolve()
    manifests={strategy:json.loads((output/strategy/'manifest.json').read_text()) for strategy in REPAIRS.values()}
    for strategy,m in manifests.items():
        if m['strategy']!=strategy or m['limit'] is not None or m['timeout']!=60 or m['workers']!=10:
            raise ValueError('Expected full frozen 60-s / ten-worker series')
    if manifests['greedy']['datasets']!=manifests['greedy_local']['datasets']:raise ValueError('Repair inputs differ')
    sat_dir=ROOT/'auswertungen/sat/results_sat_measurements_w10'
    sat_csv=sat_dir/'measurements.csv'
    with sat_csv.open(encoding='utf-8-sig',newline='') as f:
        sat_rows={(int(r['n']),r['condition'],r['target_id']):r for r in csv.DictReader(f)}
    rows=[];expected=set();provenance={}
    for n in (5,10,15,20):
        for condition,boundary in CONDITIONS.items():
            suffix=Path(f'N{n}')/condition
            with np.load(MODELS[LEAKY]/suffix/'test_predictions.npz',allow_pickle=False) as z:
                targets=z['X'].copy();original=z['predecessor'].copy();ids=[str(i) for i in z['target_id']]
            if len(set(ids))!=len(ids) or any(board_id(x)!=i for x,i in zip(targets,ids)):raise ValueError('Invalid target IDs')
            keys={(n,condition,i) for i in ids};expected.update(keys)
            density={i:min(9,int(x.sum())*10//x.size) for i,x in zip(ids,targets)}
            for name,folder in MODELS.items():
                with np.load(folder/suffix/'test_predictions.npz',allow_pickle=False) as z:
                    if [str(i) for i in z['target_id']]!=ids or not np.array_equal(z['X'],targets):raise ValueError(f'Unpaired CNN: {name}/{suffix}')
                    wrong=np.count_nonzero(step_batch(z['predecessor'],boundary)!=targets,axis=(1,2))
                csv_path=folder/suffix/'test_records.csv'
                with csv_path.open(encoding='utf-8-sig',newline='') as f:stored={r['target_id']:r for r in csv.DictReader(f)}
                if set(stored)!=set(ids):raise ValueError('CNN records incomplete')
                provenance[str(csv_path.relative_to(ROOT))]=file_sha256(csv_path)
                for i,w in zip(ids,wrong):
                    r=stored[i]
                    if int(r['wrong_target_cells'])!=w or (r['valid']=='True')!=(w==0):raise ValueError('CNN forward mismatch')
                    rows.append(dict(variant=name,n=n,condition=condition,target_id=i,density_bin=density[i],
                        valid=bool(w==0),wrong=int(w),seconds=float(r['inference_and_check_seconds']),status='VALID' if w==0 else 'INVALID'))
            for name,strategy in REPAIRS.items():
                folder=output/strategy/'records'/suffix
                if {f.stem for f in folder.glob('*.json')}!=set(ids):raise ValueError(f'Incomplete repair: {folder}')
                for target,candidate,i in zip(targets,original,ids):
                    r=json.loads((folder/(i+'.json')).read_text())
                    if r['fingerprint']!=manifests[strategy]['fingerprint']:raise ValueError('Mixed repair versions')
                    if r['target']!=target.tolist() or r['original']!=candidate.tolist():raise ValueError('Unpaired repair')
                    wrong=int(np.count_nonzero(step(np.asarray(r['predecessor'],np.uint8),boundary)!=target))
                    if wrong!=r['wrong_after'] or bool(wrong==0)!=r['valid']:raise ValueError('Repair forward mismatch')
                    seconds=60 if r['status'] in ('TIMEOUT','ERROR') else r['total_seconds']
                    rows.append(dict(variant=name,n=n,condition=condition,target_id=i,density_bin=density[i],valid=r['valid'],wrong=wrong,
                                     seconds=seconds+r['inference_seconds'],status=r['status']))
            for i in ids:
                r=sat_rows[(n,condition,i)]
                if r['solver']!='cadical300' or int(r['worker_count'])!=10:raise ValueError('Unexpected SAT baseline')
                valid=r['status']=='SAT' and r['forward_validated']=='True'
                rows.append(dict(variant=SAT,n=n,condition=condition,target_id=i,density_bin=density[i],valid=valid,wrong=None,
                    seconds=60. if r['status'] in ('TIMEOUT','ERROR') else float(r['total_seconds']),status=r['status']))
            print(f'Gepaart und vorwärts geprüft: {suffix}, {len(ids)} Ziele.',flush=True)
    if set(sat_rows)!=expected:raise ValueError('SAT targets differ from full CNN comparison')
    variants=list(MODELS)+list(REPAIRS)+[SAT]
    by_variant=defaultdict(list);by_group=defaultdict(list);by_n=defaultdict(list);by_density=defaultdict(list)
    for r in rows:
        v,n,c,b=r['variant'],r['n'],r['condition'],r['density_bin']
        by_variant[v].append(r);by_group[v,n,c].append(r);by_n[v,n].append(r);by_density[v,n,c,b].append(r)
    overall=[dict(variant=v,**aggregate(by_variant[v])) for v in variants]
    without5=[dict(variant=v,**aggregate([r for r in by_variant[v] if r['n']!=5])) for v in variants]
    groups=[dict(variant=v,n=n,condition=c,**aggregate(by_group[v,n,c]))
            for n in (5,10,15,20) for c in CONDITIONS for v in variants]
    by_size=[dict(variant=v,n=n,**aggregate(by_n[v,n])) for n in (5,10,15,20) for v in variants]
    density_rows=[]
    for v in variants:
        for n in (5,10,15,20):
            for c in CONDITIONS:
                for b in range(10):
                    subset=by_density[v,n,c,b]
                    if subset:density_rows.append(dict(variant=v,n=n,condition=c,density_bin=b,**aggregate(subset)))
    save_json(output/'summary.json',dict(overall=overall,without5=without5,groups=groups,by_size=by_size))
    write_csv(output/'paired.csv',rows)
    for filename,data in [('gruppen.csv',groups),('groessen.csv',by_size),('dichten.csv',density_rows)]:
        write_csv(output/filename,[{k:v for k,v in r.items() if k!='statuses'} for r in data])
    save_json(output/'comparison_sources.json',dict(cnn_records_sha256=provenance,sat_csv_sha256=file_sha256(sat_csv),
        repair_manifest_sha256={s:file_sha256(output/s/'manifest.json') for s in REPAIRS.values()},
        targets=len(expected),analyzer_sha256=file_sha256(Path(__file__))))
    render_report(output,overall,groups)

def render_report(output,overall,groups):
    def table(data,extra=()):
        headers=[*extra,'Variante','Gültig / Fälle','Gültig (%)','Zielzellen (%)','Mittel (ms)','Median (ms)','Timeouts','Fehler']
        result='<table><tr>'+''.join('<th>'+h+'</th>' for h in headers)+'</tr>'
        for r in data:
            cells=[*[str(r[k]) for k in extra],r['variant'],f"{r['valid']} / {r['boards']}",f"{100*r['validity']:.2f}",
                   '—' if r['target_cell_accuracy'] is None else f"{100*r['target_cell_accuracy']:.3f}",
                   f"{1000*r['mean_seconds']:.3f}",f"{1000*r['median_seconds']:.3f}",str(r['timeouts']),str(r['errors'])]
            result+='<tr>'+''.join('<td>'+html.escape(s)+'</td>' for s in cells)+'</tr>'
        return result+'</table>'
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    core=[LEAKY,*REPAIRS,SAT];labels=['Leaky ReLU','+ Zellkorrektur','+ lokale SAT-Reparatur','SAT allein']
    fig,axes=plt.subplots(1,2,figsize=(13,5));x=np.arange(8)
    for j,(name,label) in enumerate(zip(core,labels)):
        selected=[r for r in groups if r['variant']==name]
        axes[0].bar(x+(j-1.5)*.2,[100*r['validity'] for r in selected],.2,label=label)
        axes[1].plot(x,[1000*r['mean_seconds'] for r in selected],marker='o',label=label)
    ticks=[f'{n}×{n}\n{c}' for n in (5,10,15,20) for c in CONDITIONS]
    for ax in axes:ax.set_xticks(x,ticks,rotation=25);ax.legend(fontsize=8)
    axes[0].set_ylabel('Vollständig gültige Bretter (%)');axes[0].set_ylim(0,105)
    axes[1].set_ylabel('Mittlere Zeit pro Brett (ms, logarithmisch)');axes[1].set_yscale('log')
    fig.tight_layout();fig.savefig(output/'vergleich.png',dpi=160);plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,4.8))
    for name,label in zip(core,labels):
        selected=[r for r in groups if r['variant']==name]
        ax.plot(x,[1000*r['mean_seconds'] for r in selected],marker='o',label=label)
    ax.set_xticks(x,ticks,rotation=25)
    ax.set_ylabel('Mittlere Zeit pro Brett (ms, linear)')
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=9)
    ax.grid(axis='y',alpha=.2)
    fig.tight_layout();fig.savefig(output/'zeiten_linear.png',dpi=160);plt.close(fig)
    text='<!doctype html><html lang="de"><meta charset="utf-8"><title>Leaky ReLU und Reparaturen – vollständiger Vergleich</title>'
    text+='<style>body{font:16px system-ui;margin:35px auto;max-width:1500px}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:7px}img{max-width:100%}</style>'
    selected=['CNN Life / 12 ReLU',*core]
    lookup={r['variant']:r for r in overall}
    text+='<img src="vergleich.png" alt="Gültige Bretter und logarithmische Laufzeiten">'
    text+='<img src="zeiten_linear.png" alt="Laufzeiten mit linearer Achse">'
    text+='<h2>Gesamtergebnis</h2>'+table([lookup[name] for name in selected])+'</html>'
    (output/'vergleich.html').write_text(text,encoding='utf-8')
    print(json.dumps(overall,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
