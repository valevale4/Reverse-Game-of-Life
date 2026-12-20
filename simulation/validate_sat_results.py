"""Vollstaendiger SAT-Abgleich mit vorhandenen Brute-Force-JSONs.

Standard: auswertungen/bruteforce/results/ UND results_batch/. Doppelte Ziele werden nur einmal mit
SAT geloest; jede Ergebnisdatei und ihre gesamte Loesungsmenge wird geprueft.
Keine neue Brute-Force-Suche. Fehler fuehren zu Exitcode 1.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np
import pysat
from gol.core import Boundary, step
from gol.sat import LifeSAT, DEFAULT_SOLVER
from gol.sat_encoding import validate_target


def validate_files(files):
    cache={}; checks=[]; skipped=[]; errors=[]; start=perf_counter()
    for number,path in enumerate(files,1):
        try:
            d=json.loads(path.read_text(encoding='utf-8-sig'))
            if not isinstance(d,dict) or 'checked_candidates' not in d or 'target_board' not in d:
                skipped.append(dict(file=str(path),reason='kein Brute-Force-Ergebnis'));continue
            if d.get('complete_enumeration') is not True:
                skipped.append(dict(file=str(path),reason='Brute Force unvollstaendig'));continue
            target=validate_target(d['target_board']);n=len(target)
            boundary={'torus':Boundary.WRAP,'fixed_live':Boundary.FIXED_ONES,
                      'wrap':Boundary.WRAP,'fixed_ones':Boundary.FIXED_ONES}[d['boundary']]
            if d['grid_size']!=n or d['checked_candidates']!=2**(n*n) or d['total_candidates']!=2**(n*n):
                raise ValueError('Groesse/Kandidatenzahl widerspricht vollstaendigem Brute Force.')
            expected=set()
            for rec in d['predecessors']:
                board=validate_target(rec['board'])
                if board.shape!=target.shape: raise ValueError('Falsche Vorgaengergroesse')
                key=board.tobytes()
                if key in expected: raise ValueError('Doppelter Brute-Force-Vorgaenger')
                expected.add(key)
            if len(expected)!=d['predecessor_count'] or d['has_predecessor']!=bool(expected):
                raise ValueError('Brute-Force-Zaehler/Existenz stimmt nicht mit gespeicherten Boards ueberein.')
            key=(n,boundary.value,target.tobytes())
            reused=key in cache
            if not reused:
                problem=LifeSAT(target,boundary)
                first=problem.solve()
                enum=problem.enumerate_predecessors(limit=None)
                actual={b.tobytes() for b in enum.states}
                if not enum.complete or len(actual)!=enum.count:
                    raise AssertionError('SAT-Enumeration unvollstaendig oder doppelte Loesungen')
                if first.status!=enum.status: raise AssertionError('SAT-Einzelfund und Enumeration widersprechen sich')
                cache[key]=(first.status,actual)
            status,actual=cache[key]
            if status!=('SAT' if expected else 'UNSAT') or actual!=expected:
                raise AssertionError(f'Abweichung: SAT={len(actual)}, Brute Force={len(expected)}, '
                                     f'fehlend={len(expected-actual)}, zusaetzlich={len(actual-expected)}')
            checks.append(dict(file=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                               n=n,boundary=d['boundary'],status=status,count=len(actual),
                               exact_set_match=True,cached=reused))
        except (ValueError,KeyError,TypeError,OSError,AssertionError,RuntimeError) as exc:
            errors.append(dict(file=str(path),error=str(exc)))
        if number%100==0:
            print(f'{number}/{len(files)} Dateien, {len(cache)} unterschiedliche SAT-Probleme, '
                  f'{len(errors)} Fehler, {perf_counter()-start:.1f}s',flush=True)
    groups=Counter((c['n'],c['boundary'],c['status']) for c in checks)
    return dict(passed=bool(checks) and not errors,solver=DEFAULT_SOLVER,pysat_version=pysat.__version__,
                python=platform.python_version(),platform=platform.platform(),
                files_checked=len(checks),unique_problems=len(cache),
                predecessor_records_checked=sum(c['count'] for c in checks),
                unique_predecessor_solutions=sum(len(v[1]) for v in cache.values()),
                groups=[dict(n=k[0],boundary=k[1],status=k[2],files=v) for k,v in sorted(groups.items())],
                errors=errors,skipped=skipped,checks=checks)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,nargs='+',help='Ordner oder JSON-Dateien')
    p.add_argument('--output',type=Path,default=Path(__file__).resolve().parent/'auswertungen/sat/sat_validation'/'ground_truth_report.json')
    args=p.parse_args();root=Path(__file__).resolve().parent
    paths=args.input or [root/'auswertungen/bruteforce/results',root/'auswertungen/bruteforce/results_batch']
    files=set()
    for path in paths:
        if not path.exists(): p.error(f'Eingabe existiert nicht: {path}')
        files.update(path.rglob('*.json') if path.is_dir() else [path])
    report=validate_files(sorted(files))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(f"Geprueft: {report['files_checked']} Dateien, {report['unique_problems']} Probleme; "
          f"{len(report['errors'])} Fehler. Bericht: {args.output}")
    return 0 if report['passed'] else 1


if __name__=='__main__':
    sys.exit(main())
