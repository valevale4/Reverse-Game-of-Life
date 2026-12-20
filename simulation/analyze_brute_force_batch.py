"""Batch-JSONs auswerten, nur Python-Standardbibliothek (Python 3.11+).

In den simulation-Ordner legen, dann:
    python analyze_brute_force_batch.py
    python analyze_brute_force_batch.py --input auswertungen/bruteforce/results_batch/MEIN_BATCH

Ohne --input wird der neueste Batch-Unterordner neben diesem Skript verwendet.
Ausgabe im Unterordner auswertung: bericht.html sowie vier Excel-lesbare CSVs.
Das Skript liest Ergebnisdateien; es fuehrt keine neue Suche aus.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
import html
import json
import math
from pathlib import Path
import statistics as stats


def mean(values):
    return stats.mean(values) if values else None


def median(values):
    return stats.median(values) if values else None


def percent(a, b):
    return 100*a/b if b else None


def number(value, field, integer=False, nullable=False):
    if value is None and nullable:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f'{field}: Zahl erwartet')
    if not math.isfinite(value) or value < 0 or (integer and int(value) != value):
        raise ValueError(f'{field}: ungueltiger Wert')
    return int(value) if integer else float(value)


def read_run(path):
    with path.open(encoding='utf-8-sig') as f:
        d = json.load(f)
    n = number(d['grid_size'], 'grid_size', integer=True)
    if n < 3:
        raise ValueError('Gridgroesse < 3 wird nicht unterstuetzt')
    boundary = {'wrap':'torus', 'fixed_ones':'fixed_live'}.get(d['boundary'],d['boundary'])
    if boundary not in ('torus','fixed_live'):
        raise ValueError('Unbekannte Randbedingung')
    for key in ('complete_enumeration','force_zero_corners','manual_target'):
        if type(d[key]) is not bool:
            raise ValueError(f'{key}: true/false erwartet')
    board = d['target_board']
    if not isinstance(board,list) or len(board)!=n or any(
        not isinstance(row,list) or len(row)!=n or any(type(v) is not int or v not in (0,1) for v in row) for row in board):
        raise ValueError('Ungueltiges Zielboard')
    target = tuple(v for row in board for v in row)
    count = number(d['predecessor_count'],'predecessor_count',integer=True)
    checked = number(d['checked_candidates'],'checked_candidates',integer=True)
    total = number(d['total_candidates'],'total_candidates',integer=True)
    complete = d['complete_enumeration']
    if total != 2**(n*n) or checked > total or count > checked:
        raise ValueError('Widerspruechliche Kandidatenzahlen')
    if complete != (checked==total):
        raise ValueError('Vollstaendigkeitsstatus und Kandidatenzahl widersprechen sich')
    has = True if count else (False if complete else None)
    if d.get('has_predecessor') is not has:
        raise ValueError('Existenzstatus widerspricht Fundzahl/Vollstaendigkeit')
    if len(d['predecessors']) != count:
        raise ValueError('Anzahl gespeicherter Vorgaenger stimmt nicht mit Zaehler ueberein')
    seed = d.get('seed')
    if seed is not None:
        seed = number(seed,'seed',integer=True)
    return dict(file=str(path.resolve()), source_folder=str(path.parent.resolve()),
        experiment_id=d.get('experiment_id',''), n=n, seed=seed,
        manual_target=d['manual_target'], boundary=boundary,
        zero_corners=d['force_zero_corners'], target=''.join(map(str,target)),
        density=sum(target)/(n*n), live_corners=sum(board[r][c] for r,c in ((0,0),(0,-1),(-1,0),(-1,-1))),
        complete=complete, status='reachable' if has else 'unreachable' if has is False else 'unknown',
        found_count=count, exact_count=count if complete else None,
        checked_candidates=checked, total_candidates=total, abort_reason=d.get('abort_reason'))


def group_summary(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[(r['n'],r['boundary'],r['zero_corners'])].append(r)
    result=[]
    for (n,boundary,zero),group in sorted(groups.items()):
        full=[r for r in group if r['complete']]
        counts=[r['exact_count'] for r in full]
        positive=[v for v in counts if v>0]
        reachable=sum(r['status']=='reachable' for r in group)
        unknown=sum(r['status']=='unknown' for r in group)
        result.append(dict(n=n,boundary=boundary,zero_corners=zero,
            runs=len(group),complete_runs=len(full),incomplete_runs=len(group)-len(full),
            reachable=reachable,unreachable=sum(r['status']=='unreachable' for r in group),unknown=unknown,
            reachable_pct=percent(reachable,len(group)) if not unknown else None,
            unique_targets=len({r['target'] for r in group}),
            mean_density=mean([r['density'] for r in group]),
            mean_predecessors_complete=mean(counts),
            mean_predecessors_reachable_complete=mean(positive),
            median_predecessors_complete=median(counts),
            median_predecessors_reachable_complete=median(positive),
            min_predecessors_complete=min(counts) if counts else None,
            max_predecessors_complete=max(counts) if counts else None,
            std_predecessors_complete=stats.stdev(counts) if len(counts)>1 else None))
    return result


def paired_comparisons(rows, warnings):
    pairs=[]
    # Raender: Identisches Ziel innerhalb genau desselben Experimentaufrufs.
    buckets=defaultdict(list)
    for r in rows:
        key=(r['source_folder'],r['experiment_id'],r['n'],r['seed'],r['manual_target'],r['zero_corners'])
        buckets[key].append(r)
    def add(kind,a,b):
        both=a['complete'] and b['complete']
        pairs.append(dict(comparison=kind,n=a['n'],seed=a['seed'],
            zero_corners=a['zero_corners'] if kind=='boundary' else None,
            boundary=a['boundary'] if kind=='zero_corners' else None,
            variant_a='Torus' if kind=='boundary' else 'Ohne zeroCorners',
            variant_b='Fixed-Live' if kind=='boundary' else 'Mit zeroCorners',
            source_folder=a['source_folder'],file_a=a['file'],file_b=b['file'],
            status_a=a['status'],status_b=b['status'],both_complete=both,
            same_target=a['target']==b['target'],density_a=a['density'],density_b=b['density'],
            count_a=a['exact_count'],count_b=b['exact_count'],
            count_difference_b_minus_a=b['exact_count']-a['exact_count'] if both else None))
    for key,group in buckets.items():
        a=[r for r in group if r['boundary']=='torus']
        b=[r for r in group if r['boundary']=='fixed_live']
        if len(a)!=1 or len(b)!=1:
            warnings.append(f'Randpaar fehlt/mehrdeutig, nicht gepaart: {key}')
        elif a[0]['target']!=b[0]['target']:
            warnings.append(f'Randpaar mit verschiedenen Zielboards, nicht gepaart: {key}')
        else:
            add('boundary',a[0],b[0])
    # Eckenoption: gleicher Seed, gleicher Rand, gleiche Groesse, gleicher Batch.
    buckets=defaultdict(list)
    for r in rows:
        if not r['manual_target'] and r['seed'] is not None:
            buckets[(r['source_folder'],r['n'],r['seed'],r['boundary'])].append(r)
    for key,group in buckets.items():
        a=[r for r in group if not r['zero_corners']]
        b=[r for r in group if r['zero_corners']]
        if len(a)!=1 or len(b)!=1:
            warnings.append(f'zeroCorners-Paar fehlt/mehrdeutig, nicht gepaart: {key}')
            continue
        n=a[0]['n']; expected=list(a[0]['target'])
        for index in (0,n-1,n*(n-1),n*n-1): expected[index]='0'
        if ''.join(expected)!=b[0]['target']:
            warnings.append(f'zeroCorners-Paar unterscheidet sich auch ausserhalb der Ecken: {key}')
            continue
        add('zero_corners',a[0],b[0])
    return pairs


def pair_summary(pairs):
    groups=defaultdict(list)
    for p in pairs: groups[(p['comparison'],p['n'],p['zero_corners'],p['boundary'])].append(p)
    summaries=[]
    for (kind,n,zero,boundary),group in sorted(groups.items()):
        full=[p for p in group if p['both_complete']]
        outcomes=Counter((p['status_a'],p['status_b']) for p in group)
        summaries.append(dict(comparison=kind,n=n,zero_corners=zero,boundary=boundary,
            variant_a=group[0]['variant_a'],variant_b=group[0]['variant_b'],pairs=len(group),
            complete_pairs=len(full),same_target_pairs=sum(p['same_target'] for p in group),
            both_reachable=outcomes['reachable','reachable'],
            only_a_reachable=outcomes['reachable','unreachable'],
            only_b_reachable=outcomes['unreachable','reachable'],
            both_unreachable=outcomes['unreachable','unreachable'],
            unknown_pairs=sum('unknown' in (p['status_a'],p['status_b']) for p in group),
            mean_count_difference_b_minus_a=mean([p['count_difference_b_minus_a'] for p in full])))
    return summaries


def csv_write(path,rows):
    rows=[{k:v for k,v in row.items() if k!='manual_target'} for row in rows]
    if not rows:
        path.write_text('Keine auswertbaren Zeilen\n',encoding='utf-8-sig'); return
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter=';')
        writer.writeheader()
        for row in rows:
            writer.writerow({k:format(v,'.12g') if isinstance(v,float)
                             else '' if v is None else v for k,v in row.items()})


def fmt(v):
    if v is None: return '–'
    if isinstance(v,bool): return 'Ja' if v else 'Nein'
    if isinstance(v,float): return f'{v:.3f}'.rstrip('0').rstrip('.')
    return str(v)


def table(rows,columns):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+html.escape(label)+'</th>' for key,label in columns)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+html.escape(fmt(row.get(key)))+'</td>' for key,label in columns)+'</tr>' for row in rows)+'</tbody></table></div>'


def group_label(g):
    boundary={'torus':'Torus','fixed_live':'Fixed-Live'}[g['boundary']]
    return boundary+' · '+('mit' if g['zero_corners'] else 'ohne')+' zeroCorners'


def status_chart(groups):
    """100%-Balken: feste gemeinsame Skala, unbekannte Faelle bleiben sichtbar."""
    body=''
    kinds=[('reachable','Erreichbar','green'),('unreachable','Unerreichbar','gray'),('unknown','Unbekannt','amber')]
    for g in groups:
        segments=''
        values=[]
        for key,label,color in kinds:
            value=percent(g[key],g['runs'])
            values.append(f'{label}: {g[key]} ({fmt(value)} %)')
            if g[key]:
                segments+=f'<span class="{color}" style="width:{value:.6f}%" title="{label}: {g[key]} ({fmt(value)} %)"></span>'
        body+=f'<div class="chartrow"><b>{html.escape(group_label(g))}</b><div class="stack">{segments}</div><div class="small">'+ ' · '.join(values)+'</div></div>'
    legend=''.join(f'<span><i class="{c}"></i>{label}</span>' for _,label,c in kinds)
    return '<div class="chart"><h3>Wie viele getestete Ziele sind erreichbar?</h3><div class="legend">'+legend+'</div><p class="small">Anteil an allen Läufen der jeweiligen Gruppe · gemeinsame Skala 0–100 %</p>'+body+'</div>'


def count_chart(groups, reachable=False):
    suffix='reachable_complete' if reachable else 'complete'
    keys=[('mean_predecessors_'+suffix,'Mittelwert','blue'),('median_predecessors_'+suffix,'Median','orange')]
    values=[g[k] for g in groups for k,_,_ in keys if g[k] is not None]
    if not values: return ''
    scale=max(values) or 1
    body=''
    for g in groups:
        body+='<div class="chartrow"><b>'+html.escape(group_label(g))+'</b>'
        for key,label,color in keys:
            value=g[key]
            width=100*value/scale if value is not None else 0
            body+=f'<div class="metric"><span>{label}</span><div class="track"><div class="{color}" style="width:{width:.6f}%"></div></div><strong>{fmt(value)}</strong></div>'
        body+='</div>'
    title='Nur erreichbare Ziele' if reachable else 'Alle Ziele inklusive Nullen'
    return f'<div class="chart"><h3>Vorgängerzahl · {title}</h3><p class="small">Nur vollständige Suchen · lineare Skala 0–{fmt(scale)} Vorgänger · – = keine auswertbaren Fälle</p>'+body+'</div>'


def html_report(rows,groups,pairs,summaries,warnings,source):
    total=len(rows); complete=sum(r['complete'] for r in rows)
    display=[dict(g,boundary={'torus':'Torus','fixed_live':'Fixed-Live'}[g['boundary']]) for g in groups]
    common=[('n','N'),('boundary','Rand'),('zero_corners','zeroCorners')]
    content=f'<h1>Brute-Force-Auswertung</h1><p>{total} Randläufe · {complete} vollständig · {total-complete} unvollständig</p>'
    content+='<h2>1. Lösbarkeit und Zielboards</h2><p>Erreichbar = mindestens ein Vorgänger gefunden. Unerreichbar = vollständig geprüft, kein Fund. Bei Abbruch ohne Fund bleibt die Existenz unbekannt. „Erreichbar (%)“ bezieht sich auf alle Läufe der Gruppe; bei unbekannten Fällen bleibt dieser Wert offen (–). zeroCorners: Ja = vier Zielecken auf 0 gesetzt; Nein = Ecken frei.</p>'
    content+=table(display,common+[('runs','Läufe'),('complete_runs','Vollständig'),('reachable','Erreichbar'),('unreachable','Unerreichbar'),('unknown','Unbekannt'),('reachable_pct','Erreichbar (%)'),('unique_targets','Verschiedene Ziele'),('mean_density','Mittlere Dichte (0–1)')])
    for n in sorted({g['n'] for g in groups}):
        content+=f'<h3>N={n}</h3>'+status_chart([g for g in groups if g['n']==n])
    content+='<h2>2. Wie viele Vorgänger gibt es?</h2><p>Alle Vorgängerstatistiken verwenden ausschliesslich vollständige Suchen. „Alle“ enthält auch Ziele mit null Vorgängern. „Erreichbare“ enthält nur Ziele mit mindestens einem Vorgänger. Der Mittelwert ist die Summe der Vorgängerzahlen geteilt durch die Anzahl der berücksichtigten Läufe. Der Median ist der mittlere Wert nach Sortierung (bei gerader Anzahl der Mittelwert der beiden mittleren Werte).</p><p>Die Standardabweichung beschreibt die Streuung der Vorgängerzahlen über alle vollständigen Läufe inklusive Nullen: je grösser, desto stärker unterscheiden sich die Ziele. Berechnet wird die Stichproben-Standardabweichung; bei weniger als zwei vollständigen Läufen steht –.</p>'
    content+=table(display,common+[('mean_predecessors_complete','Mittelwert alle'),('mean_predecessors_reachable_complete','Mittelwert erreichbare'),('median_predecessors_complete','Median alle'),('median_predecessors_reachable_complete','Median erreichbare'),('min_predecessors_complete','Minimum alle'),('max_predecessors_complete','Maximum alle'),('std_predecessors_complete','Standardabweichung alle')])
    for n in sorted({g['n'] for g in groups}):
        subset=[g for g in groups if g['n']==n]
        content+=f'<h3>N={n}</h3><p class="small">Jedes Diagramm hat eine eigene, ausgewiesene Skala. Die Zahlen innerhalb eines Diagramms teilen dieselbe Skala.</p><div class="charts">'+count_chart(subset)+count_chart(subset,True)+'</div>'
    content+='<h2>3. Direkte Vergleiche</h2><p>Hier werden jeweils zusammengehörige Läufe verglichen. Die Differenzen verwenden nur Paare, bei denen beide Suchen vollständig sind. „Nur … erreichbar“ setzt voraus, dass die andere Variante nach vollständiger Suche keinen Vorgänger hat. Paare mit ungeklärter Lösbarkeit stehen separat.</p>'
    for kind,title,factor,a,b,explanation in [
        ('boundary','Torus gegen Fixed-Live',('zero_corners','zeroCorners'),'Torus','Fixed-Live','Identisches Zielboard und gleiche Eckenoption. Die Differenz ist Fixed-Live minus Torus: positive Werte bedeuten mehr Vorgänger unter Fixed-Live.'),
        ('zero_corners','Ohne gegen mit zeroCorners',('boundary','Rand'),'ohne zeroCorners','mit zeroCorners','Gleicher Seed und gleicher Rand. Die Zielboards unterscheiden sich höchstens an den Ecken. Die Differenz ist mit minus ohne zeroCorners: positive Werte bedeuten mehr Vorgänger mit erzwungenen toten Zielecken.')]:
        selected=[dict(g,boundary={'torus':'Torus','fixed_live':'Fixed-Live'}.get(g['boundary'],g['boundary'])) for g in summaries if g['comparison']==kind]
        content+='<h3>'+title+'</h3><p>'+explanation+'</p>'
        if not selected:
            content+='<p>Keine passenden Vergleichspaare vorhanden.</p>'
            continue
        content+=table(selected,[('n','N'),factor,('pairs','Paare'),('complete_pairs','Beide vollständig'),('both_reachable','Beide erreichbar'),('only_a_reachable','Nur '+a+' erreichbar'),('only_b_reachable','Nur '+b+' erreichbar'),('both_unreachable','Beide unerreichbar'),('unknown_pairs','Unbekannte Paare'),('mean_count_difference_b_minus_a','Mittlere Differenz der Vorgängerzahl')])
    content+='<h2>4. Interpretation und Grenzen</h2><ul><li>zeroCorners verändert das Zielboard. Der Vergleich misst somit den Effekt dieser Zielerzeugung. Bei p=0.5 sinkt die erwartete Gesamtdichte durch zeroCorners auf 3×3 von 50 % auf rund 27.8 %, auf 4×4 auf 37.5 % und auf 5×5 auf 42 %.</li><li>Bei der verwendeten Fixed-Live-Variante sind die Zellen ausserhalb des Grids lebendig; die Zellen innerhalb des Grids entwickeln sich nach den normalen Regeln. Eine lebendige Zielecke ist dabei unmöglich. Vier tote Zielecken garantieren dagegen keinen Vorgänger.</li><li>Wiederholte Zielboards werden als ausgeführte Seed-Versuche mitgezählt. Die Zahl verschiedener Ziele wird separat gezeigt. Zufallsversuche garantieren keine vollständige Abdeckung aller möglichen Boards.</li><li>Bei unvollständigen Suchen sind Fundzahlen nur Untergrenzen. Vorgängerstatistiken berücksichtigen nur vollständige Suchen; bei vielen Abbrüchen kann diese Auswahl verzerrt sein.</li><li>Keine statistischen Signifikanzbehauptungen und keine allgemeine Mindestgrösse für Orphans aus dieser Stichprobe ableiten.</li><li>Die JSON-Struktur und Zählangaben werden geprüft. Dieses Skript simuliert die gespeicherten Vorgänger nicht erneut vorwärts.</li></ul>'
    css="""body{font:16px/1.55 system-ui,sans-serif;max-width:1500px;margin:32px auto;padding:0 24px;color:#172b3a;background:#fafcfd}h1{font-size:32px}h2{margin-top:38px;color:#174d69}h3{font-size:19px}p{max-width:1100px}.scroll{overflow-x:auto}table{border-collapse:collapse;font-size:14px;background:white;width:100%}th,td{padding:10px;border:1px solid #d7e0e6;text-align:right}th{background:#e8f0f5}td:first-child,th:first-child{text-align:left}.charts{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,480px),1fr));gap:20px}.chart{background:white;border:1px solid #d7e0e6;border-radius:10px;padding:20px;margin:16px 0}.chart h3{margin-top:0}.chartrow{margin:20px 0}.small{font-size:13px;color:#455b68}.legend{display:flex;gap:18px;flex-wrap:wrap}.legend i{display:inline-block;width:12px;height:12px;margin-right:7px}.stack{height:22px;display:flex;background:#edf1f4;margin:6px 0}.stack span{height:100%}.green{background:#16735b}.gray{background:#a8b5c2}.amber{background:#e9b54a}.blue{background:#24739a}.orange{background:#c57823}.metric{display:grid;grid-template-columns:80px minmax(30px,1fr) 85px;gap:8px;align-items:center;margin:8px 0;font-size:13px}.metric strong{text-align:right}.track{height:14px;background:#edf1f4}.track div{height:100%}li{margin:8px 0}@media print{body{font-size:11px;margin:0}.chart{break-inside:avoid}.scroll{overflow:visible}table{font-size:8px}th,td{padding:4px}*{print-color-adjust:exact}}"""
    return '<!doctype html><html lang="de"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Brute-Force-Auswertung</title><style>'+css+'</style></head><body>'+content+'</body></html>'


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input',type=Path,help='Batch-Ordner (JSONs auch in Unterordnern)')
    parser.add_argument('--output',type=Path,help='Standard: Unterordner auswertung')
    args=parser.parse_args()
    if args.input is None:
        base=Path(__file__).resolve().parent/'auswertungen/bruteforce/results_batch'
        candidates=[p for p in base.glob('N[345]_seeds*') if p.is_dir() and any(p.glob('*.json'))]
        if not candidates: parser.error('Kein Batch gefunden. --input PFAD angeben.')
        source=max(candidates,key=lambda p:p.name.rsplit('_',1)[-1])
    else: source=args.input.resolve()
    if not source.is_dir(): parser.error('Eingabe muss ein existierender Ordner sein')
    warnings=[]; rows=[]
    partials=list(source.rglob('*.partial'))
    if partials: warnings.append(f'{len(partials)} unfertige .partial-Dateien ignoriert.')
    for path in sorted(source.rglob('*.json')):
        try: rows.append(read_run(path))
        except (ValueError,KeyError,TypeError,OSError,OverflowError) as exc:
            warnings.append(f'Nicht ausgewertet: {path.name}: {exc}')
    if not rows: parser.error('Keine gueltigen Ergebnisdateien gefunden. '+ '; '.join(warnings[:3]))
    if any(r['manual_target'] for r in rows):
        warnings.append('Die Eingabe enthaelt von Hand vorgegebene Ziele; Gruppenstatistiken fassen alle Eingabeziele zusammen.')
    identity_counts=Counter((r['source_folder'],r['experiment_id'],r['boundary']) for r in rows)
    if any(v>1 for v in identity_counts.values()):
        warnings.append('Doppelte Experimentkennungen vorhanden. Gruppen enthalten alle Dateien; mehrdeutige Paare werden ausgelassen.')
    groups=group_summary(rows)
    pairs=paired_comparisons(rows,warnings)
    summaries=pair_summary(pairs)
    out=args.output.resolve() if args.output else source/'auswertung'
    out.mkdir(parents=True,exist_ok=True)
    csv_write(out/'gruppen.csv',groups)
    csv_write(out/'laeufe.csv',rows)
    csv_write(out/'paare.csv',pairs)
    csv_write(out/'paarvergleich.csv',summaries)
    (out/'bericht.html').write_text(html_report(rows,groups,pairs,summaries,warnings,source),encoding='utf-8')
    print(f'{len(rows)} Randlaeufe, {len(groups)} Gruppen, {len(pairs)} direkte Paare ausgewertet.')
    print(f'Bericht im Browser oeffnen: {out / "bericht.html"}')
    print(f'CSV-Dateien: {out}')
    for warning in warnings: print('Hinweis: '+warning)


if __name__=='__main__':
    main()
