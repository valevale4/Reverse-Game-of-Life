"""Dichte-Batches auswerten; Diagramme und BF/SAT-Klassenvergleich (0, 1, >=2).

python analyze_density_batch.py
python analyze_density_batch.py --input auswertungen/results_density_classification

Erzeugt analyse/bericht.html, summary.json, comparison.json und PNG-Diagramme.
Unvollstaendige/fehlende Laeufe werden niemals als 0 Vorgaenger gezaehlt.
"""
from __future__ import annotations
import argparse
import base64
from collections import defaultdict
import html
import json
from pathlib import Path

import numpy as np
from run_density_batch import read_metadata

def classification(meta):
    count = meta["predecessor_count"]
    return "2+" if count >= 2 else str(count) if meta["complete_enumeration"] else None



def read_result(path, case):
    metadata = read_metadata(path)
    if metadata.get('schema') != 'life_density_result_v1':
        raise ValueError('Unbekanntes Dateiformat')
    for key, value in case.items():
        if metadata.get(key) != value:
            raise ValueError(f'Abweichende Metadaten: {key}')
    n = case['grid_size']
    # Nur gefundene Boards speichern: bei Klassifikation maximal zwei IDs.
    # Ein Bitfeld ueber 2**(N*N) Kandidaten waere bei N=20 unmoeglich.
    membership = set()
    count = 0
    inside = False
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            text = line.strip()
            if text == '"predecessors": [':
                inside = True
                continue
            if not inside:
                continue
            if text == '],':
                break
            board = np.asarray(json.loads(text.lstrip(',')))
            if board.shape != (n,n) or not np.all((board == 0) | (board == 1)):
                raise ValueError('Ungueltiges Vorgaengerboard')
            index = sum(int(v) << bit for bit,v in enumerate(board.ravel()))
            if index in membership:
                raise ValueError('Doppelter Vorgaenger')
            membership.add(index)
            count += 1
    if count != metadata['predecessor_count']:
        raise ValueError('Boardliste und Vorgaengerzahl widersprechen sich')
    complete = metadata['complete_enumeration']
    if metadata['exact_predecessor_count'] != (count if complete else None):
        raise ValueError('Falsche Kennzeichnung der exakten Vorgaengerzahl')
    expected_status = 'SAT' if count else 'UNSAT' if complete else 'UNKNOWN'
    if metadata['status'] != expected_status:
        raise ValueError('Falscher SAT-Status')
    return metadata, membership


def analyze(folder):
    manifest = json.loads((folder/'targets.json').read_text(encoding='utf-8'))
    if manifest.get('schema') != 'life_density_targets_v1':
        raise ValueError('Ungueltiges Zielmanifest')
    cases = manifest['cases']
    if len({c['case_id'] for c in cases}) != len(cases):
        raise ValueError('Doppelte Fall-IDs im Zielmanifest')
    methods = [m for m in ('bruteforce','sat') if (folder/m).is_dir()]
    if not methods:
        raise ValueError('Noch keine Ergebnisse vorhanden')
    groups = {}
    comparisons = []
    problems = []
    for case in cases:
        loaded = {}
        for method in methods:
            key = (method,case['boundary'],case['density'])
            if key not in groups:
                groups[key] = dict(method=method,boundary=case['boundary'],density=case['density'],grid_size=case['grid_size'],
                    planned=0,complete=0,missing=0,incomplete=0,invalid=0,
                    zero=0,one=0,multiple=0,actual_densities=[],target_hashes=[])
            group = groups[key]
            group['planned'] += 1
            group['actual_densities'].append(case['actual_density'])
            group['target_hashes'].append(case['target_sha256'])
            path = folder/method/(case['case_id']+'.json')
            if not path.exists():
                group['missing'] += 1
                continue
            try:
                meta,bits = read_result(path,case)
                if meta.get('method') != method:
                    raise ValueError('Falsches Verfahren')
                loaded[method] = (meta,bits)
                if classification(meta) is not None:
                    group['complete'] += 1
                    count = meta['predecessor_count']
                    group['zero' if count == 0 else 'one' if count == 1 else 'multiple'] += 1
                else:
                    group['incomplete'] += 1
            except (ValueError,KeyError,TypeError,OSError) as exc:
                group['invalid'] += 1
                problems.append(dict(file=str(path),error=str(exc)))
        comparison = dict(case_id=case['case_id'],boundary=case['boundary'],density=case['density'],seed=case['seed'])
        if len(loaded) != 2:
            comparison['status'] = 'missing_or_invalid_partner'
        else:
            bf, bf_bits = loaded['bruteforce']
            sat, sat_bits = loaded['sat']
            comparison.update(bruteforce_count=bf['predecessor_count'],sat_count=sat['predecessor_count'])
            bc, sc = classification(bf), classification(sat)
            comparison.update(bruteforce_class=bc, sat_class=sc,
                              solutions_equal=None, count_equal=None)
            if bc is None or sc is None:
                comparison['status'] = 'incomplete'
            else:
                comparison['class_equal'] = bc == sc
                comparison['status'] = 'match' if bc == sc else 'DIFFERENCE'
                # Nur vollstaendige Mengen sind exakt vergleichbar. Zwei
                # Verfahren duerfen unterschiedliche erste zwei Boards finden.
                if bf['complete_enumeration'] and sat['complete_enumeration']:
                    comparison.update(count_equal=bf['predecessor_count']==sat['predecessor_count'],
                                      solutions_equal=bf_bits==sat_bits)
                    if not comparison['count_equal'] or not comparison['solutions_equal']:
                        comparison['status'] = 'DIFFERENCE'
        comparisons.append(comparison)
    for group in groups.values():
        group['mean_actual_density'] = float(np.mean(group.pop('actual_densities')))
        group['unique_targets'] = len(set(group.pop('target_hashes')))
    return list(groups.values()), comparisons, problems


def table(headers,rows):
    return '<table><thead><tr>'+''.join('<th>'+html.escape(str(x))+'</th>' for x in headers)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join('<td>'+html.escape(str(x))+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table>'


def render(folder,groups,comparisons,problems):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, FormatStrFormatter
    out = folder/'analyse'
    out.mkdir(exist_ok=True)
    (out/'summary.json').write_text(json.dumps(groups,indent=2),encoding='utf-8')
    (out/'comparison.json').write_text(json.dumps(dict(cases=comparisons,invalid_files=problems),indent=2),encoding='utf-8')
    body = ['<h1>Vorgänger nach Zieldichte</h1>',
        '<p>Gezählt werden eindeutig klassifizierte Zielboards (Seed-Versuche), keine einzelnen Vorgänger. '
        'Die drei Linien zeigen, wie viele Zielboards 0, 1 oder mehr als 1 Vorgänger haben. '
        'Fehlende, ungültige und noch nicht klassifizierbare Läufe sind aus den Linien ausgeschlossen.</p>',
        '<p>Die x-Achse zeigt die vorgegebene Wahrscheinlichkeit für lebendige Zielzellen. '
        'Bei Fixed-Live werden danach die vier Zielecken auf 0 gesetzt. Die tatsächliche Dichte '
        'steht zusätzlich in der Tabelle. Die inneren Vorgängerecken bleiben frei.</p>']
    panels = {}
    for method,boundary in sorted({(g['method'],g['boundary']) for g in groups}):
        rows = sorted([g for g in groups if (g['method'],g['boundary'])==(method,boundary)],key=lambda g:g['density'])
        title = ('Brute Force' if method=='bruteforce' else 'SAT')+' – '+('Torus, normale Ziele' if boundary=='torus' else 'Fixed-Live, Zielecken = 0')
        title += f" (N={rows[0]['grid_size']})"
        fig, ax = plt.subplots(figsize=(9,4.8))
        for key,label,color,style,marker in [('zero','0 Vorgänger','#d1495b','-','o'),('one','1 Vorgänger','#247ba0','--','s'),('multiple','Mehr als 1 Vorgänger','#27864b',':','^')]:
            ax.plot([g['density'] for g in rows],[g[key] if g['complete'] else np.nan for g in rows],
                    marker=marker,linestyle=style,markerfacecolor='none',label=label,color=color,linewidth=2)
        ax.set(title=title,xlabel='Vorgegebene Dichte (vor Eckenzwang)',ylabel='Anzahl Zielboards (Klasse bestimmt)')
        ax.set_xticks([g['density'] for g in rows])
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.2g'))
        ax.yaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylim(-0.15,max(g['planned'] for g in rows)+0.5)
        ax.grid(alpha=0.2)
        ax.legend()
        fig.tight_layout()
        path = out/f'{method}_{boundary}.png'
        fig.savefig(path,dpi=160)
        plt.close(fig)
        encoded = base64.b64encode(path.read_bytes()).decode('ascii')
        panels[(method,boundary)] = ['<h3>'+html.escape(title)+'</h3>',f'<img alt="Drei-Linien-Diagramm" src="data:image/png;base64,{encoded}">',
            table(['Dichte','Geplant','Klasse bestimmt','0 Vorg.','1 Vorg.','>1 Vorg.','Unentschieden','Fehlend','Ungültig','Ø tatsächliche Dichte','Verschiedene Ziele'],
            [[format(g['density'],'.2g'),g['planned'],g['complete'],g['zero'],g['one'],g['multiple'],g['incomplete'],g['missing'],g['invalid'],f"{g['mean_actual_density']:.3f}",g['unique_targets']] for g in rows])]
    for boundary in ('torus', 'fixed_live'):
        if not any(b == boundary for _, b in panels):
            continue
        body.append('<h2>'+('Torus' if boundary == 'torus' else 'Fixed-Live, Zielecken = 0')+'</h2>')
        # Feste Spalten: Brute Force links, SAT rechts, auch bei fehlenden Daten.
        body.append('<div class="comparison-grid">')
        for method, label in (('bruteforce','Brute Force'), ('sat','SAT')):
            panel = panels.get((method,boundary))
            body.append('<section>'+(''.join(panel[:2]) if panel else '<h3>'+label+'</h3><p>Noch keine Ergebnisse.</p>')+'</section>')
        body.append('</div><div class="comparison-grid">')
        for method, label in (('bruteforce','Brute Force'), ('sat','SAT')):
            panel = panels.get((method,boundary))
            body.append('<section><h3>'+label+' – Details</h3><div class="table-scroll">'+(panel[2] if panel else '<p>Noch keine Ergebnisse.</p>')+'</div></section>')
        body.append('</div>')
    stats = defaultdict(int)
    for row in comparisons:
        stats[row['status']] += 1
    body += ['<h2>Brute Force gegen SAT</h2>',
        '<p>Verglichen werden dieselben Ziele, Seeds und Randbedingungen in den Klassen 0, 1 und mindestens 2. '
        'Zwei Funde beweisen die Klasse mindestens 2, aber keine exakte Gesamtzahl. '
        'Die beiden Verfahren dürfen unterschiedliche erste Vorgänger finden. Nur wenn beide Mengen '
        'vollständig enumeriert sind, werden zusätzlich Anzahl und Lösungsmenge exakt verglichen.</p>',
        table(['Ergebnis','Anzahl'],[['Übereinstimmende Klassen',stats['match']],['Unterschiede',stats['DIFFERENCE']],
              ['Unvollständige Paare',stats['incomplete']],['Partner fehlt oder ist ungültig',stats['missing_or_invalid_partner']]])]
    differences = [r for r in comparisons if r['status']=='DIFFERENCE']
    if differences:
        body.append(table(['Fall','Brute Force','SAT','Gleiche Lösungsmenge'],[[r['case_id'],r['bruteforce_count'],r['sat_count'],r['solutions_equal']] for r in differences]))
    if problems:
        body.append(table(['Ungültige Datei','Grund'],[[r['file'],r['error']] for r in problems]))
    body += ['<h2>Interpretation</h2>',
        '<p>Die Zahl geplanter Seeds je Dichte steht in den Tabellen. Gleiche Seeds koppeln die '
        'Dichtevarianten; wiederholte Zielboards werden als wiederholte Versuche gezählt. '
        'Die Tabelle nennt zusätzlich die Anzahl verschiedener Ziele.</p>',
        '<p>Der Randvergleich umfasst zugleich unterschiedliche Eckenvorgaben. Unterschiede zwischen '
        'Torus und Fixed-Live lassen sich deshalb nicht allein der Randbedingung zuschreiben. '
        'Brute Force und SAT sind dagegen innerhalb jeder Bedingung direkt vergleichbar.</p>']
    page = '<!doctype html><html lang="de"><meta charset="utf-8"><title>Dichteanalyse</title><style>body{font:16px system-ui;max-width:1800px;margin:35px auto;padding:0 20px;color:#202830}img{max-width:100%}table{border-collapse:collapse;font-size:14px;width:100%}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}th{background:#f1f4f7}h2{margin-top:36px}.comparison-grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:24px}.comparison-grid section{min-width:0}.table-scroll{overflow-x:auto}h3{font-size:17px}@media(max-width:700px){.comparison-grid{grid-template-columns:1fr}}</style>'+''.join(body)+'</html>'
    (out/'bericht.html').write_text(page,encoding='utf-8')
    print(f"Uebereinstimmende Klassen: {stats['match']}; Unterschiede: {stats['DIFFERENCE']}; ungueltige Dateien: {len(problems)}")
    print(out/'bericht.html')
    return 1 if differences or problems else 0


def render_sizes(folders, output):
    """SAT-Groessenvergleich; Diagramm- und Tabellenansicht pro Rand."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FormatStrFormatter
    groups, problems, sources = [], [], []
    seen = set()
    for folder in folders:
        rows, _, errors = analyze(folder)
        sat_rows = [g for g in rows if g['method'] == 'sat']
        if not sat_rows:
            raise ValueError(f'Keine SAT-Ergebnisgruppe in {folder}')
        for row in sat_rows:
            key = (row['grid_size'], row['boundary'], row['density'])
            if key in seen:
                raise ValueError(f'Doppelte Groesse/Rand/Dichte: {key}; nur einen Ordner je Groesse angeben.')
            seen.add(key)
        groups.extend(sat_rows)
        problems.extend(errors)
        sources.append(str(folder))
    sizes = sorted({g['grid_size'] for g in groups})
    if len(sizes) > 4:
        raise ValueError('Diese Ansicht unterstuetzt hoechstens vier Groessen.')
    output.mkdir(parents=True, exist_ok=True)
    (output/'summary.json').write_text(json.dumps(dict(sources=sources,groups=groups,invalid_files=problems),indent=2),encoding='utf-8')
    fragments = []
    series = [('zero','0 Vorgänger','#d1495b','-','o'),('one','1 Vorgänger','#247ba0','--','s'),('multiple','Mindestens 2 Vorgänger','#27864b',':','^')]
    for boundary in ('torus','fixed_live'):
        selected = [g for g in groups if g['boundary']==boundary]
        if not selected:
            continue
        fig, axes = plt.subplots(2,2,figsize=(12,6.5),sharex=True,sharey=True)
        common_densities = sorted({g['density'] for g in selected})
        tables = []
        for slot,ax in enumerate(axes.ravel()):
            if slot >= len(sizes):
                ax.set_axis_off()
                continue
            n = sizes[slot]
            rows = sorted([g for g in selected if g['grid_size']==n],key=lambda g:g['density'])
            if not rows:
                ax.set_title(f'{n}×{n}: keine Ergebnisse')
                ax.set_ylim(-2,102)
                tables.append(f'<article><h3>{n}×{n}</h3><p>Keine Ergebnisse.</p></article>')
                continue
            for key,label,color,style,marker in series:
                # Nenner: ALLE geplanten Seeds. Ungeklaerte Faelle bleiben
                # sichtbar: die drei Klassen summieren sich dann nicht zu 100%.
                ax.plot([g['density'] for g in rows], [100*g[key]/g['planned'] for g in rows],
                    color=color,linestyle=style,marker=marker,markerfacecolor='none',label=label,linewidth=1.7)
            complete, planned = sum(g['complete'] for g in rows), sum(g['planned'] for g in rows)
            ax.set_title(f'{n}×{n} – {complete}/{planned} klassifiziert',fontsize=11)
            ax.set_ylim(-2,102)
            ax.set_xticks(common_densities)
            ax.xaxis.set_major_formatter(FormatStrFormatter('%.2g'))
            ax.set_yticks([0,25,50,75,100])
            ax.grid(alpha=.2)
            ax.label_outer()
            values = []
            for g in rows:
                values.append([format(g['density'],'.2g'),g['planned'],g['zero'],g['one'],g['multiple'],
                               g['planned']-g['complete']])
            tables.append(f'<article><h3>{n}×{n}</h3>'+table(['Dichte','Geplant','0','1','≥2','Unklar'],values)+'</article>')
        handles = next((ax.get_legend_handles_labels()[0] for ax in axes.ravel() if ax.get_legend_handles_labels()[0]), [])
        fig.legend(handles,[s[1] for s in series],loc='upper center',ncol=3,frameon=False)
        fig.supxlabel('Vorgegebene Dichte vor Eckenzwang',fontsize=11)
        fig.supylabel('Anteil der geplanten Zielboards (%)',fontsize=11)
        fig.tight_layout(rect=(.025,.025,1,.93),pad=1.2)
        path = output/f'sat_groessen_{boundary}.png'
        fig.savefig(path,dpi=150)
        plt.close(fig)
        encoded = base64.b64encode(path.read_bytes()).decode('ascii')
        label = 'Torus' if boundary=='torus' else 'Fixed-Live, Zielecken = 0'
        fragments.append(f'<section class="boundary" id="{boundary}"><h2>{label}</h2>'
            f'<div class="chart-view"><img alt="SAT-Groessenvergleich" src="data:image/png;base64,{encoded}"></div>'
            '<div class="table-view grid">'+''.join(tables)+'</div></section>')
    error_html = table(['Datei','Fehler'],[[p['file'],p['error']] for p in problems]) if problems else '<p>Keine ungültigen Dateien.</p>'
    details = table(['Größe','Rand','Dichte','Klassifiziert','Geplant','Unentschieden','Fehlend','Ungültig','Ø tatsächliche Dichte','Verschiedene Ziele'],
        [[g['grid_size'],g['boundary'],g['density'],g['complete'],g['planned'],g['incomplete'],g['missing'],g['invalid'],f"{g['mean_actual_density']:.3f}",g['unique_targets']] for g in groups])
    page = '''<!doctype html><html lang="de"><meta charset="utf-8"><title>SAT – Größenvergleich</title>
<style>body{font:14px system-ui;color:#202830;margin:15px auto;max-width:1500px;padding:0 18px}h1{font-size:22px;margin:8px 0}h2{font-size:18px;margin:8px 0}h3{margin:6px 0}.controls{display:flex;gap:12px;align-items:center;flex-wrap:wrap}button{padding:7px 14px;cursor:pointer;border:1px solid #aaa;border-radius:5px;background:#eef2f6}button.active{background:#d4e5fa;border-color:#2865aa}.boundary{display:none}.boundary.selected{display:block}.chart-view img{width:100%;height:calc(100vh - 190px);max-height:740px;min-height:300px;object-fit:contain}.grid{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:14px 25px}.table-view{display:none}body.tables .chart-view{display:none}body.tables .table-view{display:grid}table{border-collapse:collapse;width:100%;font-size:13px}td,th{padding:4px 7px;border-bottom:1px solid #ddd;text-align:right}th{background:#eff3f7}details{margin-top:20px;overflow-x:auto}.note{margin:7px 0;font-size:13px}@media(max-width:650px){.grid{grid-template-columns:1fr}.chart-view img{height:auto}}</style>
<h1>SAT: Vorgängerklassen nach Dichte und Boardgröße</h1>
<p class="note">Vergleich in Prozent der geplanten Seeds, damit 100 und 1000 Versuche vergleichbar sind. Fehlende oder unentschiedene Fälle gehören zu keiner Klasse; die Summe kann dann unter 100% liegen.</p>
<div class="controls"><button data-boundary="torus" onclick="chooseBoundary('torus')">Torus</button><button data-boundary="fixed_live" onclick="chooseBoundary('fixed_live')">Fixed-Live</button><span>Ansicht:</span><button data-view="charts" onclick="chooseView(false)">Vier Diagramme</button><button data-view="tables" onclick="chooseView(true)">Vier Tabellen</button></div>
'''+''.join(fragments)+'''<details><summary>Details und Datenqualität</summary><p>Die Dichte ist die Zufallswahrscheinlichkeit vor dem Eckenzwang; die tatsächliche Dichte steht unten. Gleiche Seeds koppeln Dichtevarianten. Wiederholte Zielboards zählen als Seed-Versuche. Dieser Bericht vergleicht SAT über Größen; der BF-/SAT-Vergleich bleibt in der Analyse eines einzelnen Ordners verfügbar.</p>'''+error_html+details+'''</details>
<script>function chooseBoundary(id){document.querySelectorAll('.boundary').forEach(e=>e.classList.toggle('selected',e.id===id));document.querySelectorAll('[data-boundary]').forEach(e=>e.classList.toggle('active',e.dataset.boundary===id))}function chooseView(tables){document.body.classList.toggle('tables',tables);document.querySelectorAll('[data-view]').forEach(e=>e.classList.toggle('active',e.dataset.view===(tables?'tables':'charts')))}chooseBoundary(document.querySelector('.boundary').id);chooseView(false);</script></html>'''
    (output/'bericht.html').write_text(page,encoding='utf-8')
    print(output/'bericht.html')
    return 1 if problems else 0


def main():
    p = argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--input',type=Path,nargs='+',default=[Path(__file__).resolve().parent/'auswertungen/results_density_classification'])
    p.add_argument('--compare-sizes',action='store_true',help='SAT-Groessenansicht, auch mit nur einem Ordner')
    p.add_argument('--output-dir',type=Path,default=Path(__file__).resolve().parent/'auswertungen/sat/analyse_sat_sizes')
    a = p.parse_args()
    try:
        folders = [path.resolve() for path in a.input]
        if a.compare_sizes or len(folders) > 1:
            return render_sizes(folders,a.output_dir.resolve())
        groups,comparisons,problems = analyze(folders[0])
        return render(folders[0],groups,comparisons,problems)
    except (OSError,ValueError,KeyError) as exc:
        p.error(str(exc))


if __name__=='__main__':
    raise SystemExit(main())
