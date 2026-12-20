"""Run the two selected repairs only on frozen Leaky ReLU predictions."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
OUTPUT=ROOT/'auswertungen/cnn/leaky_repair_final_seed42'

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check-only',action='store_true')
    args=p.parse_args()
    def run(script,*options):
        subprocess.run([sys.executable,str(ROOT/script),*map(str,options)],cwd=ROOT,check=True)
    for strategy in ('greedy','greedy_local'):
        output=OUTPUT/strategy
        command=['--strategy',strategy,'--solver','cadical195','--timeout','60','--workers','10','--output-dir',output]
        print(f'Leaky-ReLU-Vergleich: {strategy}',flush=True)
        if args.check_only:run('run_cnn_local_repair.py',*command,'--check-only')
        else:
            run('run_cnn_local_repair.py',*command)
            run('validate_local_repair.py',output)
    if not args.check_only:
        run('analyze_leaky_repair_comparison.py','--output-dir',OUTPUT)
        print(f'Fertig: {OUTPUT / "vergleich.html"}',flush=True)

if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:
        print('Abgebrochen. Gespeicherte Fälle bleiben erhalten; denselben Befehl zum Fortsetzen verwenden.',flush=True)
        raise SystemExit(130)
