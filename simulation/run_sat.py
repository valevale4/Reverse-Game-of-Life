"""SAT-Einstieg: gleiche Ziele wie Brute Force, beide Raender, JSON-Ausgabe.

python run_sat.py --n 4 --seed 42 --force-zero-corners
python run_sat.py --target-json results/DATEI.json --all
python run_sat.py --manual-target examples/target4.txt --max-solutions 10
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import pysat
from gol.brute_force import make_target, load_target
from gol.core import Boundary
from gol.sat import LifeSAT, DEFAULT_SOLVER

BOUNDARIES = {'torus': Boundary.WRAP, 'fixed_live': Boundary.FIXED_ONES}


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--n',type=int,default=4)
    p.add_argument('--seed',type=int,default=42)
    source = p.add_mutually_exclusive_group()
    source.add_argument('--manual-target',type=Path,help='TXT oder JSON-Matrix; Groesse aus Datei')
    source.add_argument('--target-json',type=Path,help='Brute-Force-Ergebnis: Ziel UND Rand daraus uebernehmen')
    p.add_argument('--boundary',choices=['both',*BOUNDARIES],default=None,
                   help='Standard beide; bei --target-json der gespeicherte Rand')
    p.add_argument('--force-zero-corners',action='store_true',help='Nur zufaelliges Ziel: Ecken auf 0 setzen')
    modes=p.add_mutually_exclusive_group()
    modes.add_argument('--all',action='store_true',help='Alle Vorgaenger bis abschliessendem UNSAT suchen')
    modes.add_argument('--max-solutions',type=int,default=1,help='Standard 1; Zahl bei Limit nur Untergrenze')
    p.add_argument('--conf-budget',type=int,default=None,help='Konfliktbudget PRO Solveraufruf, kein Zeitlimit')
    p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parent/'auswertungen/sat/results_sat')
    args=p.parse_args()
    try:
        if args.max_solutions < 1 or (args.conf_budget is not None and args.conf_budget < 1):
            raise ValueError('Loesungslimit und Konfliktbudget muessen positiv sein.')
        if args.force_zero_corners and (args.target_json or args.manual_target):
            raise ValueError('zeroCorners nur bei zufaelligen Zielen verwenden; Dateiziele bleiben exakt erhalten.')
        saved = None
        if args.target_json:
            saved=json.loads(args.target_json.read_text(encoding='utf-8-sig'))
            target=saved['target_board']
            stored={'wrap':'torus','fixed_ones':'fixed_live'}.get(saved['boundary'],saved['boundary'])
            selection=args.boundary or stored
        elif args.manual_target:
            target=load_target(args.manual_target);selection=args.boundary or 'both'
        else:
            target=make_target(args.n,args.seed,args.force_zero_corners);selection=args.boundary or 'both'
        selected=list(BOUNDARIES) if selection=='both' else [selection]
        stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        args.output_dir.mkdir(parents=True,exist_ok=True)
        for name in selected:
            problem=LifeSAT(target,BOUNDARIES[name])
            result=problem.enumerate_predecessors(limit=None if args.all else args.max_solutions,
                                                  conf_budget=args.conf_budget)
            report=dict(schema_version=1,method='sat',solver=DEFAULT_SOLVER,pysat_version=pysat.__version__,
                grid_size=problem.size,boundary=name,target_board=problem.target.tolist(),
                seed=saved.get('seed') if saved else None if args.manual_target else args.seed,
                source_file=str(args.target_json or args.manual_target) if args.target_json or args.manual_target else None,
                force_zero_corners=saved.get('force_zero_corners',False) if saved else args.force_zero_corners,
                status=result.status,predecessor_count=result.count,exact_predecessor_count=result.exact_count,
                complete_enumeration=result.complete,stop_reason=result.stop_reason,
                max_solutions=None if args.all else args.max_solutions,conf_budget=args.conf_budget,
                n_variables=problem.cnf.nv,n_clauses=len(problem.cnf.clauses),
                all_solutions_forward_validated=True,predecessors=[b.tolist() for b in result.states])
            path=args.output_dir/f'N{problem.size}_{stamp}_{name}_sat.json'
            path.write_text(json.dumps(report,indent=2),encoding='utf-8')
            count=str(result.count) if result.complete else f'mindestens {result.count}'
            if result.status=='UNKNOWN': count=f'{result.count} gefunden, Existenz unentschieden'
            print(f'{name}: {result.status}, {count} Vorgaenger; vollstaendig={result.complete}\n{path}')
    except (ValueError,KeyError,OSError) as exc:
        p.error(str(exc))


if __name__=='__main__':
    main()
