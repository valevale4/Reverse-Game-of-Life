"""Repair saved Leaky ReLU predictions without retraining or changing old results.

Default: all 25,020 historical test targets, 60 seconds per invalid board, radii
1/2/3. --limit selects a density-stratified pilot per size/boundary. Resume is
allowed only with identical inputs, settings and code. Results are exploratory:
these test data have already been used to select Leaky ReLU.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import html
import importlib.metadata
import json
from pathlib import Path
import platform
from queue import Queue, Empty
import threading
from copy import deepcopy
from time import perf_counter
import numpy as np
from experiment_data import CONDITIONS, board_id, file_sha256, save_json, stratified_indices
from gol.core import step_batch, step
from local_repair_worker import RepairWorker

ROOT = Path(__file__).resolve().parent
BASE = ROOT/'auswertungen/cnn/testvergleich_leaky_seed42/life_12_leaky'
MODELS = ROOT/'auswertungen/cnn/results_cnn_leaky_seed42'
CRASH_FIX_PREDECESSOR = {
    'local_repair_worker.py':'da3973fbb10c018e891de727c871be48a3726b13b5724b26caa99d398c23e5f7',
    'run_cnn_local_repair.py':'e9a641afef3f664c27116b0a7fa38af946c98cf295dc64994aa2a0108ba7f9d1',
}


def compatible_resume(stored,current):
    """Only the audited crash-handling update; algorithms/data must be identical."""
    if stored==current:return stored['fingerprint']
    if any(stored.get('code_sha256',{}).get(k)!=v for k,v in CRASH_FIX_PREDECESSOR.items()):
        raise ValueError('Unrecognized previous code version')
    candidate=deepcopy(current)
    candidate['code_sha256'].update(CRASH_FIX_PREDECESSOR)
    candidate.pop('fingerprint')
    candidate['fingerprint']=hashlib.sha256(json.dumps(candidate,sort_keys=True).encode()).hexdigest()
    if candidate!=stored:raise ValueError('Inputs, algorithm, environment or settings changed')
    return stored['fingerprint']


def prepare(args):
    groups, descriptors = [], []
    for n in (5, 10, 15, 20):
        for condition, boundary in CONDITIONS.items():
            folder = BASE/f'N{n}'/condition
            path = folder/'test_predictions.npz'
            with np.load(path, allow_pickle=False) as z:
                X, candidates, ids = z['X'], z['predecessor'], z['target_id']
            with np.load(ROOT/'data_cnn_equal'/f'N{n}'/condition/'test.npz', allow_pickle=False) as z:
                if not np.array_equal(X, z['X']):
                    raise ValueError(f'Test order changed: {folder}')
            if any(board_id(x) != str(i) for x, i in zip(X, ids)) or len(set(ids)) != len(ids):
                raise ValueError(f'Target IDs invalid: {folder}')
            summary = json.loads((folder/'test_summary.json').read_text())
            checkpoint = MODELS/f'N{n}'/condition/'best.pt'
            config = json.loads(checkpoint.with_name('config.json').read_text())
            if config['activation'] != 'leaky_relu' or config['negative_slope'] != .01:
                raise ValueError('Expected Leaky ReLU with slope .01')
            if summary['checkpoint_sha256'] != file_sha256(checkpoint):
                raise ValueError('Checkpoint no longer matches predictions')
            wrong = np.count_nonzero(step_batch(candidates, boundary) != X, axis=(1, 2))
            if int((wrong == 0).sum()) != summary['cnn']['valid_boards']:
                raise ValueError('Stored Leaky results fail independent forward check')
            with (folder/'test_records.csv').open(newline='', encoding='utf-8') as f:
                times = {r['target_id']: float(r['inference_and_check_seconds']) for r in csv.DictReader(f)}
            selected = (np.arange(len(X)) if args.limit is None else
                        stratified_indices(X, min(args.limit, len(X)),
                                           np.random.SeedSequence([42, n, int(condition == 'fixed_live')])))
            tasks = [dict(n=n, condition=condition, target_id=str(ids[i]), source_index=int(i),
                          target=X[i], candidate=candidates[i],
                          inference_seconds=times[str(ids[i])]) for i in selected]
            groups.append(tasks)
            descriptors.append(dict(n=n, condition=condition, count=len(tasks),
                                    available=len(X), predictions_sha256=file_sha256(path),
                                    records_sha256=file_sha256(folder/'test_records.csv'),
                                    checkpoint_sha256=summary['checkpoint_sha256'],
                                    selected_indices=[int(i) for i in selected]))
    code = {name:file_sha256(ROOT/name) for name in
            ('run_cnn_local_repair.py','local_repair_worker.py','gol/local_repair.py',
             'gol/local_repair_v2.py','gol/restricted_encoding.py','gol/regional_repair.py','gol/cell_repair.py','gol/core.py','gol/sat_encoding.py','experiment_data.py')}
    config = dict(schema=1, timeout=args.timeout, radii=args.radii, workers=args.workers,
                  scheduling='shared_per_board_queue_v1',
                  strategy=args.strategy,
                  local_solver=None if args.strategy=='greedy' else args.solver if args.strategy.startswith('regions') else 'glucose3' if args.strategy!='legacy' else 'cadical300',
                  local_conflict_budget=100 if args.strategy in ('compact','bounded','local','greedy_compact','greedy_local') else None,
                  max_local_fraction=.5 if args.strategy in ('compact','bounded','local','greedy_compact','greedy_local') else None,
                  greedy_max_flips=32 if args.strategy.startswith('greedy') else None,
                  region_phase_hints=args.strategy=='regions' if args.strategy.startswith('regions') else None,
                  limit=args.limit, seed=42, solver=args.solver, datasets=descriptors,
                  code_sha256=code, python=platform.python_version(), numpy=np.__version__,
                  pysat=importlib.metadata.version('python-sat'), platform=platform.platform(),
                  timing='Repair deadline includes CNF/setup/solve/child verification; startup/cleanup separate.',
                  interpretation='Exploratory paired historical-test comparison, not a new untouched test.')
    config['fingerprint'] = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    return groups, config


def report(output, groups, config):
    rows, all_records = [], []
    for tasks in groups:
        records = [json.loads((output/'records'/f"N{t['n']}"/t['condition']/(t['target_id']+'.json')).read_text()) for t in tasks]
        all_records.extend(records)
        before = sum(r['wrong_before'] == 0 for r in records)
        after = sum(r['valid'] for r in records)
        rows.append(dict(n=tasks[0]['n'], boundary=tasks[0]['condition'], boards=len(records),
                         leaky_valid=before, repaired_valid=after, added=after-before,
                         timeouts=sum(r['status']=='TIMEOUT' for r in records),
                         errors=sum(r['status']=='ERROR' for r in records),
                         local_unsat=sum(r['status']=='LOCAL_UNSAT' for r in records),
                         local_limit=sum(r['status']=='LOCAL_LIMIT' for r in records),
                         split_region_boards=sum(any(a.get('components_in_round',1)>1 for a in r['attempts']) for r in records),
                         global_scope_repairs=sum(bool(r['status']=='REPAIRED' and r['attempts'] and r['attempts'][-1]['global_scope']) for r in records),
                         target_cell_accuracy_before=1-sum(r['wrong_before'] for r in records)/sum(r['n']**2 for r in records),
                         target_cell_accuracy_after=1-sum(r['wrong_after'] for r in records)/sum(r['n']**2 for r in records),
                         mean_repair_seconds=float(np.mean([r['total_seconds'] if r['total_seconds'] is not None else config['timeout'] for r in records])),
                         mean_wall_seconds=float(np.mean([r['wall_seconds'] for r in records])),
                         mean_cnn_plus_repair_seconds=float(np.mean([r['inference_seconds']+r['wall_seconds'] for r in records]))))
    with (output/'gruppen.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    save_json(output/'summary.json',dict(config_fingerprint=config['fingerprint'],groups=rows,
              boards=len(all_records),leaky_valid=sum(r['wrong_before']==0 for r in all_records),
              repaired_valid=sum(r['valid'] for r in all_records),
              errors=sum(r['status']=='ERROR' for r in all_records),
              elapsed_repair_wall_seconds=sum(r['wall_seconds'] for r in all_records)))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    x=np.arange(len(rows));fig,ax=plt.subplots(figsize=(12,5))
    ax.bar(x-.19,[100*r['leaky_valid']/r['boards'] for r in rows],.38,label='Leaky ReLU')
    ax.bar(x+.19,[100*r['repaired_valid']/r['boards'] for r in rows],.38,label='Leaky ReLU + Nachbearbeitung')
    ax.set_xticks(x,[f"{r['n']}×{r['n']}\n{r['boundary']}" for r in rows]);ax.set_ylabel('Vollständig gültige Vorgänger (%)')
    ax.set_ylim(0,105);ax.legend();fig.tight_layout();fig.savefig(output/'vergleich.png',dpi=160);plt.close(fig)
    columns=['n','boundary','boards','leaky_valid','repaired_valid','added','timeouts','errors','local_unsat','local_limit','global_scope_repairs']
    table='<tr>'+''.join('<th>'+k+'</th>' for k in columns)+'</tr>'
    table+=''.join('<tr>'+''.join('<td>'+html.escape(str(r[k]))+'</td>' for k in columns)+'</tr>' for r in rows)
    (output/'bericht.html').write_text('<!doctype html><html lang="de"><meta charset="utf-8"><title>Lokale Reparatur</title>'
        '<style>body{font:17px system-ui;max-width:1100px;margin:35px auto}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #ccc}img{max-width:100%}</style>'
        '<h1>Leaky ReLU mit Nachbearbeitung</h1><p>Gepaarter Vergleich auf denselben gespeicherten Testzielen. '
        'Bereits gültige Vorgänger bleiben unverändert. Gezählt werden nur exakt vorwärts geprüfte Lösungen.</p>'
        f'<p>{len(all_records)} Testfälle; Budget {config["timeout"]} s pro ungültigem Brett; Radien {config["radii"]}; '
        f'Strategie {html.escape(config["strategy"])}; gewählter Solver {html.escape(config["solver"])} (bei regions für Teilprobleme, bei local nicht verwendet). '
        'Wenn die Fehlerumgebungen das ganze Brett abdecken, wird der Versuch als globale Suche ausgewiesen.</p>'
        '<img src="vergleich.png"><table>'+table+'</table>'
        '<p>added: zusätzlich gelöst; global_scope_repairs: davon mit vollständig freigegebenem Brett. '
        'LOCAL_UNSAT bedeutet nur Unlösbarkeit unter den eingefrorenen Zellen. LOCAL_LIMIT: lokale Suche begrenzt oder Region zu gross; '
        'bei Strategie local wird keine globale Suche gestartet. TIMEOUT ist kein UNSAT.</p>'
        '<p>Strategie regions trennt unabhängige Abhängigkeitsgruppen und schützt alle beeinflussten Zielzellen. '
        'Nur verbleibende Fehlerregionen werden über die Radien erweitert und bei Kopplung zusammengeführt. '
        'Kein separater globaler Fallback und kein Konfliktlimit: Das gemeinsame Zeitbudget gilt für alle Teilprobleme. '
        'Zusammengewachsene Regionen können das ganze Brett abdecken. Unvollständige Reparaturen werden nicht als gelöst gezählt.</p>'
        '<p>greedy: regelbasierte Zellkorrektur ohne SAT, höchstens 32 strikt fehlerreduzierende Einzeländerungen. '
        'greedy_local: danach kurze lokale SAT-Reparatur ohne globale Suche; greedy_compact: danach bisheriger kompakter Hybrid mit globalem Fallback. '
        'IMPROVED bezeichnet eine bessere Zellgenauigkeit ohne vollständig gültiges Brett. UNCHANGED bezeichnet einen unveränderten ungültigen Vorschlag. '
        'Das gemeinsame Zeitbudget umfasst auch die Zellkorrektur; die CSV weist Zielzellgenauigkeit vorher/nachher aus.</p>'
        '<p>ERROR bezeichnet einen technischen Prozessabbruch, keine Aussage zur Lösbarkeit. Solche Fälle werden nicht automatisch wiederholt. '
        'Für mean_repair_seconds werden sie konservativ mit dem vollen Budget bewertet; ihre beobachtete Zeit bleibt separat in den Rohdaten. '
        'Mittlere beobachtete Laufzeiten sind nur zusammen mit der Fehlerquote zu interpretieren.</p>'
        '<p>Die CSV enthält auch die Reparaturzeit, tatsächliche Laufzeit inklusive Prozessneustarts und die Summe mit der früher gemessenen CNN-Zeit. '
        'Diese Summe ist keine neu gemessene Ende-zu-Ende-Inferenz. Parallele Worker teilen sich CPU-Ressourcen.</p>'
        '<p>Die Testdaten wurden bereits zur Modellbeurteilung verwendet. Dieser Vergleich ist explorativ; '
        'ein abschliessender unabhängiger Test benötigt neue, vorher eingefrorene Ziele.</p></html>',encoding='utf-8')
    print(json.dumps(rows,ensure_ascii=False,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,default=None,
                   help='Default folder includes timeout and optional pilot size')
    p.add_argument('--limit',type=int,default=None,help='Pilot: maximum cases per size/boundary')
    p.add_argument('--timeout',type=float,default=60.,
                   help='Total repair deadline per invalid board, across all radii (default: 60 seconds)')
    p.add_argument('--radii',type=int,nargs='+',default=[1,2,3])
    p.add_argument('--workers',type=int,default=10)
    p.add_argument('--strategy',choices=['legacy','bounded','compact','local','regions','regions_unhinted','greedy','greedy_compact','greedy_local'],default='compact',
                   help='regions: independent subproblems, no global fallback; local: bounded local union; compact/bounded: global fallback')
    p.add_argument('--check-only',action='store_true')
    p.add_argument('--solver',choices=['cadical195','cadical300'],default=None,
                   help='Global fallback solver; default cadical195 (legacy: cadical300)')
    args=p.parse_args()
    if args.solver is None:args.solver='cadical300' if args.strategy=='legacy' else 'cadical195'
    if args.strategy=='legacy' and args.solver!='cadical300':p.error('Legacy strategy requires cadical300')
    if not np.isfinite(args.timeout) or args.timeout<=0 or args.workers<1 or (args.limit is not None and args.limit<1):p.error('Positive budgets/counts required')
    if not args.radii or min(args.radii)<1 or args.radii != sorted(set(args.radii)):p.error('Increasing positive radii required')
    if args.output_dir is None:
        series='seed42' if args.limit is None else f'pilot{args.limit}_seed42'
        args.output_dir=ROOT/f'auswertungen/cnn/local_repair_leaky_{series}_{args.timeout:g}s_w{args.workers}_{args.strategy}_{args.solver}'
    groups,config=prepare(args);output=args.output_dir.resolve()
    print(f"Geprüft: {sum(map(len,groups))} Fälle in 8 Gruppen.",flush=True)
    print(f"Reparaturbudget: {args.timeout:g} s insgesamt pro ungültigem Brett; "
          f"Radien: {args.radii}; Worker: {args.workers}; Ausgabe: {output}",flush=True)
    execution_fingerprint=config['fingerprint']
    record_fingerprint=execution_fingerprint
    if output.exists():
        if not (output/'manifest.json').exists():raise ValueError('Missing manifest')
        stored=json.loads((output/'manifest.json').read_text())
        record_fingerprint=compatible_resume(stored,config)
        if record_fingerprint!=execution_fingerprint:
            print('Geprüfte Fortsetzung nach reiner Fehlerbehandlungs-Korrektur; bestehende Messungen bleiben unverändert.',flush=True)
            if not args.check_only:
                save_json(output/f'crash_fix_execution_{execution_fingerprint[:12]}.json',
                          dict(original_manifest_fingerprint=record_fingerprint,execution_config=config,
                               note='Unchanged SAT algorithms/budgets. Native process exits are recorded as ERROR; next case uses a fresh worker.'))
    existing=sum((output/'records'/f"N{t['n']}"/t['condition']/(t['target_id']+'.json')).exists() for tasks in groups for t in tasks)
    print(f'Bereits gespeichert: {existing}; offen: {sum(map(len,groups))-existing}.',flush=True)
    if args.check_only:return
    if not output.exists():
        output.mkdir(parents=True);save_json(output/'manifest.json',config)
    # Create shared directories before parallel writers (avoids Windows mkdir races).
    for tasks in groups:
        (output/'records'/f"N{tasks[0]['n']}"/tasks[0]['condition']).mkdir(parents=True,exist_ok=True)
    stop=threading.Event()
    pending=Queue()
    for tasks in groups:
        for task in tasks:pending.put(task)
    total=pending.qsize()
    completed=0
    progress_lock=threading.Lock()
    def worker_run(slot):
        nonlocal completed
        worker=RepairWorker(args.strategy, global_solver=args.solver)
        try:
            while not stop.is_set():
                try:t=pending.get_nowait()
                except Empty:return
                path=output/'records'/f"N{t['n']}"/t['condition']/(t['target_id']+'.json')
                if path.exists():
                    old=json.loads(path.read_text())
                    if old['fingerprint']!=record_fingerprint:raise ValueError('Invalid resume record')
                    if old['target']!=t['target'].tolist() or old['original']!=t['candidate'].tolist():raise ValueError('Saved inputs differ')
                    board=np.asarray(old['predecessor'],np.uint8)
                    if old['valid'] != bool(np.array_equal(step(board,CONDITIONS[t['condition']]),t['target'])):raise ValueError('Invalid saved result')
                else:
                    r=worker.measure(t['target'],t['candidate'],t['condition'],args.timeout,tuple(args.radii))
                    if r['status']=='UNSAT':raise RuntimeError('Global UNSAT on reachable historical target')
                    r.update({k:v for k,v in t.items() if k not in ('target','candidate')})
                    r.update(fingerprint=record_fingerprint,execution_fingerprint=execution_fingerprint,
                             target=t['target'].tolist(),original=t['candidate'].tolist(),
                             worker_slot=slot, worker_pid=r.get('worker_pid',worker.process.pid if worker.process is not None else None))
                    if r['status']=='ERROR':print(f"Technischer Solverabbruch: N{t['n']} {t['condition']} {t['target_id']}; nächster Fall mit frischem Prozess.",flush=True)
                    save_json(path,r)
                with progress_lock:
                    completed+=1
                    if completed%25==0 or completed==total:
                        print(f"Gesamt: {completed}/{total}; zuletzt N{t['n']} {t['condition']}",flush=True)
        except BaseException:
            stop.set()
            raise
        finally:worker.close()
    pool=ThreadPoolExecutor(max_workers=args.workers)
    try:
        futures=[pool.submit(worker_run,slot) for slot in range(1,args.workers+1)]
        for f in futures:f.result()
    finally:
        stop.set();pool.shutdown(wait=True,cancel_futures=True)
    report(output,groups,config)
    print(f"Fertig: {output/'bericht.html'}",flush=True)


if __name__=='__main__':main()
