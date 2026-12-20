"""SAT-Messwerte als CSV/JSON/HTML und Skalierungsdiagramm auswerten."""
from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
from experiment_data import save_json, CONDITIONS, board_id
from gol.core import step

TIMES = ('encoding_seconds', 'solver_setup_seconds', 'solver_seconds', 'validation_seconds', 'total_seconds')


def summarize(rows, planned):
    statuses = {s: sum(row['status'] == s for row in rows)
                for s in ('SAT', 'UNSAT', 'TIMEOUT', 'UNKNOWN', 'ERROR')}
    solved = [row for row in rows if row['status'] == 'SAT' and row['forward_validated'] is True]
    result = {'planned': planned, 'recorded': len(rows), 'missing': max(0, planned-len(rows)),
              **statuses, 'validated_sat': len(solved),
              'success_rate': len(solved) / planned if planned else None,
              'timing_population': 'nur erfolgreich geloeste und vorwaerts validierte Boards',
              'timing_samples': len(solved)}
    for field in TIMES:
        values = [row[field] for row in solved if row.get(field) is not None]
        result[field] = ({'median': float(np.median(values)), 'p90': float(np.percentile(values,90)),
                          'mean': float(np.mean(values)), 'max': float(np.max(values))} if values else None)
    for field in ('n_variables', 'n_clauses'):
        values = [row[field] for row in rows if row.get(field) is not None]
        result[field] = ({'min': min(values), 'median': float(np.median(values)), 'max': max(values)}
                         if values else None)
    return result


def analyze(directory):
    directory = Path(directory)
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    fingerprint = manifest['fingerprint']
    rows, seen = [], set()
    descriptor_map = {(d['n'], d['condition']): d for d in manifest['datasets']}
    for path in sorted((directory / 'records').glob('N*/*/*.json')):
        row = json.loads(path.read_text(encoding='utf-8'))
        if row.get('fingerprint') != fingerprint or row['status'] not in ('SAT','UNSAT','TIMEOUT','UNKNOWN','ERROR'):
            raise ValueError(f'Unpassendes/ungueltiges Ergebnis: {path}')
        X = np.asarray(row['target'])
        if X.shape != (row['n'],row['n']) or not np.all((X==0)|(X==1)) or board_id(X) != row['target_id']:
            raise ValueError(f'Ungueltiges Ziel: {path}')
        key = (row['n'],row['condition'],row['target_id'])
        if key in seen or key[:2] not in descriptor_map:
            raise ValueError(f'Doppeltes/unbekanntes Ergebnis: {path}')
        seen.add(key)
        if row['status'] == 'SAT':
            P = np.asarray(row.get('predecessor'))
            if P.shape != X.shape or not np.all((P==0)|(P==1)) or row.get('forward_validated') is not True or not np.array_equal(step(P,CONDITIONS[row['condition']]),X):
                raise ValueError(f'SAT-Vorwaertspruefung fehlgeschlagen: {path}')
        rows.append(row)
    groups, density_groups = defaultdict(list), defaultdict(list)
    for row in rows:
        key = (row['n'],row['condition'])
        groups[key].append(row)
        density_groups[key + (min(9,10*row['target_population']//(row['n']**2)),)].append(row)
    summaries = []
    for key, descriptor in sorted(descriptor_map.items()):
        if len(groups[key]) > descriptor['selected']:
            raise ValueError(f'Mehr Ergebnisse als geplant fuer {key}')
        summary = {'n':key[0], 'condition':key[1], **summarize(groups[key],descriptor['selected'])}
        # Bei unterbrochenen Laeufen sind Dichten der fehlenden Boards unbekannt.
        summary['target_density_groups'] = [
            {'bin': b, 'lower':b/10,'upper':(b+1)/10,
             **summarize(density_groups[key+(b,)], len(density_groups[key+(b,)]))}
            for b in range(10)]
        summaries.append(summary)
    result = {'solver':manifest['solver'], 'timeout_seconds':manifest['timeout_seconds'],
              'worker_count': manifest.get('worker_count',1),
              'datasets':summaries,
              'notes': ['Zeitstatistik nur fuer validierte SAT-Ergebnisse; Timeouts nicht als schnelle Ergebnisse zaehlen.',
                        'TIMEOUT ist weder UNSAT noch ein bewiesener Garden-of-Eden-Zustand.',
                        'Alle Eingaben besitzen einen bekannten vorwaerts validierten Vorgaenger.',
                        'Dichtegruppen beziehen sich bei Teilresultaten nur auf vorhandene Ergebnisdateien.',
                        'Encoding-Klauselzahl ist die erzeugte CNF inklusive Variablen-Tautologien, vor Solver-Vorverarbeitung.',
                        'total_seconds ohne Prozessstart, Datei-I/O und Datenvorpruefung; observed_wall_seconds inkl. Kommunikation.',
                        f"Worker: {manifest.get('worker_count',1)}. Parallele Suchen teilen sich CPU und Speicher; Laufzeiten nicht mit seriellen Messungen vermischen."]}
    save_json(directory/'summary.json',result)
    columns = ['n','condition','source_index','target_id','target_density','target_population','solver','status',
               'forward_validated','timeout','timeout_phase','n_variables','n_clauses',*TIMES,
               'observed_wall_seconds','measurement_complete','worker_count']
    with (directory/'measurements.csv').open('w',encoding='utf-8-sig',newline='') as handle:
        writer = csv.DictWriter(handle,fieldnames=columns,extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    plot_available = False
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        pass
    else:
        fig, axes = plt.subplots(2,2,figsize=(11,7),layout='constrained')
        for condition,color in [('torus','#2266bb'),('fixed_live','#d76a16')]:
            subset = [s for s in summaries if s['condition']==condition]
            x = [s['n'] for s in subset]
            for ax,field,title in [(axes[0,0],'encoding_seconds','Encoding: Median (nur SAT)'),
                                    (axes[0,1],'total_seconds','Gesamt: Median (nur SAT)'),
                                    (axes[1,0],'n_clauses','Erzeugte Klauseln: Median')]:
                y = [s[field]['median'] if s[field] else np.nan for s in subset]
                ax.plot(x,y,'o-',label=condition,color=color)
                ax.set_title(title)
                ax.set_ylabel('Sekunden' if field.endswith('seconds') else 'Anzahl')
                ax.set_xlabel('N (Grid N x N)')
                ax.grid(alpha=.25)
            axes[1,1].plot(x,[100*s['success_rate'] for s in subset],'o-',label=condition,color=color)
        axes[1,1].set(title='Validierte Loesungen / geplante Tests',xlabel='N (Grid N x N)',ylabel='Prozent',ylim=(0,105))
        axes[1,1].grid(alpha=.25)
        for ax in axes.ravel():
            ax.set_xticks(sorted({s['n'] for s in summaries}))
            ax.legend()
        fig.savefig(directory/'sat_scaling.png',dpi=150)
        plt.close(fig)
        plot_available = True
    def fmt(value):
        return '–' if value is None else f'{value:.6f}'
    parts = ['<!doctype html><html lang="de"><meta charset="utf-8"><title>SAT-Messungen</title>',
             '<style>body{font:15px system-ui;margin:25px;color:#172638}table{border-collapse:collapse;margin:16px 0;width:100%}th,td{padding:7px;border-bottom:1px solid #ddd;text-align:right}th:first-child,td:first-child{text-align:left}.wide{overflow:auto}img{max-width:1100px;width:100%}p{max-width:1000px}</style>',
             '<h1>SAT-Hauptversuche und Skalierung</h1>',
             f"<p>Solver: {html.escape(manifest['solver'])}; Zeitlimit: {manifest['timeout_seconds']:g} Sekunden pro Board. "
              f"Worker: {manifest.get('worker_count',1)}. "
             'Jeweils erster Vorgaenger, frischer Solver, verbindliche Forward-Pruefung.</p>',
             '<p><b>Laufzeitkennzahlen beziehen sich nur auf erfolgreich geloeste Boards.</b> '
             'Timeouts, Fehler und fehlende Ergebnisse werden gesondert ausgewiesen. '
             'Bei vielen Timeouts koennen die Zeiten der geloesten Teilmenge die Schwierigkeit unterschaetzen.</p>']
    if plot_available:
        parts.append('<img src="sat_scaling.png" alt="SAT-Skalierung">')
    for condition in CONDITIONS:
        parts.extend([f'<h2>{html.escape(condition)}</h2>', '<div class="wide"><table><tr><th>Grid</th><th>Geplant</th><th>SAT</th><th>Timeout</th><th>UNSAT</th><th>Unklar/Fehler</th><th>Fehlend</th><th>Erfolg %</th><th>Encoding Median s</th><th>Solve Median s</th><th>Gesamt Median s</th><th>Gesamt P90 s</th><th>Variablen</th><th>Klauseln Median</th></tr>'])
        for s in summaries:
            if s['condition']!=condition:
                continue
            def median(field): return s[field]['median'] if s[field] else None
            values = [f"{s['n']} x {s['n']}",s['planned'],s['SAT'],s['TIMEOUT'],s['UNSAT'],s['UNKNOWN']+s['ERROR'],s['missing'],
                      f"{100*s['success_rate']:.2f}",fmt(median('encoding_seconds')),fmt(median('solver_seconds')),
                      fmt(median('total_seconds')),fmt(s['total_seconds']['p90'] if s['total_seconds'] else None),
                      median('n_variables'),median('n_clauses')]
            parts.append('<tr>'+''.join(f'<td>{v}</td>' for v in values)+'</tr>')
        parts.append('</table></div>')
        for s in summaries:
            if s['condition']!=condition: continue
            parts.append(f"<details><summary>Zieldichten {s['n']} x {s['n']}</summary><table><tr><th>Zieldichte</th><th>Erfasst</th><th>SAT</th><th>Timeout</th><th>Sonstige</th><th>Gesamt Median s (nur SAT)</th></tr>")
            for d in s['target_density_groups']:
                label=f"[{d['lower']:.1f}, {d['upper']:.1f}{']' if d['bin']==9 else ')'}"
                parts.append(f"<tr><td>{label}</td><td>{d['recorded']}</td><td>{d['SAT']}</td><td>{d['TIMEOUT']}</td><td>{d['UNSAT']+d['UNKNOWN']+d['ERROR']}</td><td>{fmt(d['total_seconds']['median'] if d['total_seconds'] else None)}</td></tr>")
            parts.append('</table></details>')
    parts.extend(['<h2>Hinweise</h2><ul>', *[f'<li>{html.escape(note)}</li>' for note in result['notes']],'</ul></html>'])
    (directory/'report.html').write_text('\n'.join(parts),encoding='utf-8')
    print(f'Auswertung: {directory / "report.html"}',flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',default='auswertungen/sat/results_sat_measurements')
    args = parser.parse_args()
    try:
        analyze(args.input)
    except (ValueError,OSError) as exc:
        parser.error(str(exc))
