"""N=5 (wahlweise N=3/4): 50 Seeds x 2 Eckenoptionen x 2 Raender = 200 Randlaeufe.

Neben run_brute_force.py in den Ordner simulation legen.
Start (5x5, 50 Seeds, 4 Worker): python run_brute_force_batch.py
4x4: python run_brute_force_batch.py --n 4
Kurztest (3x3): python run_brute_force_batch.py --n 3 --seed-count 2
Seriell: python run_brute_force_batch.py --workers 1

Bis zu vier echte Prozesse rechnen parallel. Jeder prueft beide Raender nacheinander.
Parallele Zeiten enthalten Konkurrenz um CPU/I/O. Fuer Laufzeitvergleiche ohne
solche Konkurrenz workers=1 verwenden. Keine neuen Pakete erforderlich.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime, timezone
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

CONFIG = {
    'n': 5,              # Gridgroesse: 3, 4 oder 5
    'start_seed': 0,       # Beginn der Seed-Folge (Standard: 0 bis 49)
    'seed_count': 50,
    'workers': 6,
    'output_dir': str(Path(__file__).resolve().parent / 'auswertungen/bruteforce/results_batch'),
}


def worker(n, seed, zero_corners, output_dir):
    # Hauptthread eines separaten Prozesses: Signalhandler der Engine funktioniert.
    from gol.brute_force import run_experiment
    results = run_experiment(n=n, seed=seed, manual_target=None,
        force_zero_corners=zero_corners, max_runtime_seconds=None,
        output_dir=output_dir, quiet=True)
    return 0 if all(r['complete_enumeration'] for r in results) else 2


def run_job(n, seed, zero, folder, stopped):
    if stopped.is_set():
        return seed, zero, None, 0.0, ''
    start = time.perf_counter()
    # Threads organisieren externe Prozesse; die Berechnung laeuft ausserhalb
    # des Python-GIL. sys.executable verwendet denselben Python-Interpreter.
    cmd = [sys.executable, str(Path(__file__).resolve()), '--worker',
           '--n', str(n), '--start-seed', str(seed), '--zero-corners', str(int(zero)),
           '--output-dir', str(folder)]
    try:
        result = subprocess.run(cmd, cwd=Path(__file__).resolve().parent,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding='utf-8', errors='replace')
        return seed, zero, result.returncode, time.perf_counter()-start, (result.stderr+result.stdout).strip()
    except OSError as exc:
        return seed, zero, 1, time.perf_counter()-start, str(exc)


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--n',type=int,choices=(3,4,5),default=CONFIG['n'],help='Gridgroesse (Standard: 5)')
    p.add_argument('--start-seed',type=int,default=CONFIG['start_seed'])
    p.add_argument('--seed-count',type=int,default=CONFIG['seed_count'])
    p.add_argument('--workers',type=int,choices=(1,2,3,4),default=CONFIG['workers'])
    p.add_argument('--output-dir',type=Path,default=CONFIG['output_dir'])
    p.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--zero-corners',type=int,choices=(0,1),default=0,help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.start_seed<0 or args.seed_count<1:
        p.error('start-seed muss >= 0 sein, seed-count mindestens 1')
    if not (Path(__file__).resolve().parent/'gol'/'brute_force.py').exists():
        p.error('Diese Datei neben run_brute_force.py in den simulation-Ordner legen')
    if args.worker:
        return worker(args.n,args.start_seed,bool(args.zero_corners),args.output_dir.resolve())
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    folder = args.output_dir.resolve()/f'N{args.n}_seeds{args.start_seed}-{args.start_seed+args.seed_count-1}_{stamp}'
    folder.mkdir(parents=True,exist_ok=False)
    jobs = iter((s,z) for s in range(args.start_seed,args.start_seed+args.seed_count) for z in (False,True))
    total = args.seed_count*2
    stopped = threading.Event()
    def stop(signum,frame):
        stopped.set()
    old = signal.signal(signal.SIGINT,stop)
    start = time.perf_counter()
    complete = failed = finished = 0
    print(f'N={args.n} | Seeds {args.start_seed} bis {args.start_seed+args.seed_count-1} | '
          f'{args.workers} Worker\n{total} Zielversuche = {total*2} Randlaeufe = '
          f'{total*2} JSON-Dateien bei vollstaendigem Erfolg.\nAusgabe: {folder}',flush=True)
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            pending = set()
            def submit_next():
                if stopped.is_set(): return
                job = next(jobs,None)
                if job is not None:
                    pending.add(pool.submit(run_job,args.n,*job,folder,stopped))
            for _ in range(args.workers): submit_next()
            announced = False
            while pending:
                done,_ = wait(pending,timeout=0.2,return_when=FIRST_COMPLETED)
                if stopped.is_set() and not announced:
                    print('Abbruch: keine neuen Auftraege. Aktive Prozesse werden abgewartet.',flush=True)
                    announced = True
                for future in done:
                    pending.remove(future)
                    seed,zero,code,elapsed,message = future.result()
                    finished += 1
                    if code==0:
                        complete += 1
                        status='OK (beide Raender vollstaendig)'
                    elif code is None:
                        status='NICHT GESTARTET'
                    else:
                        failed += 1
                        status='UNVOLLSTAENDIG / FEHLER'
                    print(f'[{finished}/{total}] seed={seed}, zeroCorners={zero}: {status} | '
                          f'Auftrag {elapsed:.2f}s | Batch {time.perf_counter()-start:.1f}s',flush=True)
                    if code not in (0,None) and message: print(message[-4000:],flush=True)
                    submit_next()
        print(f'\nFertig: {complete}/{total} Zielversuche vollstaendig '
              f'({complete*2} Randlaeufe); {failed} unvollstaendig/fehlgeschlagen.\n'
              f'Batchdauer: {time.perf_counter()-start:.2f}s\nErgebnisse: {folder}',flush=True)
    finally:
        signal.signal(signal.SIGINT,old)
    return 130 if stopped.is_set() else 1 if failed else 0


if __name__=='__main__':
    raise SystemExit(main())
