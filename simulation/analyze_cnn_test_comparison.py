"""Verify the frozen CNN test predictions and assemble a shared comparison."""
from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from experiment_data import CONDITIONS, density_bins, file_sha256, load_split, save_json
from gol.core import step_batch


ROOT = Path(__file__).resolve().parent
CNN = ROOT / 'auswertungen/cnn'
OUTPUT = CNN / 'testvergleich_seed42'
TEST_ROOTS = {}
MODELS = {
    'bce_12': ('BCE · 12 Schichten', CNN / 'results_cnn_seed42', '#64748b'),
    'life_12': ('Life Loss · 12 mit Maske', CNN / 'results_cnn_rule_comparison_seed42/rule_all', '#2563eb'),
    'life_6': ('Life Loss · 6 mit Maske', CNN / 'results_cnn_depth6_seed42', '#176f63'),
    'life_12_ohne_maske': ('Life Loss · 12 ohne Maske', CNN / 'results_cnn_nomask_seed42', '#b55815'),
}
CONDITION_NAMES = {'torus': 'Torus', 'fixed_live': 'Fixed Live'}
GROUPS = [(n, condition) for n in (5, 10, 15, 20) for condition in CONDITIONS]
ZERO = 'immer_leer'


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def measure_group(model, source, n, condition, data):
    suffix = Path(f'N{n}') / condition
    output = TEST_ROOTS.get(model, OUTPUT) / model / suffix
    summary = json.loads((output/'test_summary.json').read_text(encoding='utf-8'))
    if summary['checkpoint_sha256'] != file_sha256(source/suffix/'best.pt'):
        raise ValueError(f'Checkpoint seit Test verändert: {output}')
    if (summary['evaluation_device'], summary['evaluation_threads']) != ('cpu', 4):
        raise ValueError(f'Unterschiedliche Auswertungsumgebung: {output}')
    target, ids = data['X'], data['target_id']
    with np.load(output/'test_predictions.npz', allow_pickle=False) as archive:
        if not (np.array_equal(archive['target_id'], ids) and np.array_equal(archive['X'], target)):
            raise ValueError(f'Andere Testbretter: {output}')
        prediction = archive['predecessor']
    wrong = (step_batch(prediction, CONDITIONS[condition]) != target).sum(axis=(1, 2))
    records = read_csv(output/'test_records.csv')
    if not (len(records) == len(ids) and all(
            (r['target_id'], int(r['n']), r['condition'], int(r['wrong_target_cells']), r['valid'])
            == (ident, n, condition, error, str(error == 0))
            for r, ident, error in zip(records, ids, wrong))):
        raise ValueError(f'Vorwärtsprüfung stimmt nicht mit Testprotokoll überein: {output}')
    if int((wrong == 0).sum()) != summary['cnn']['valid_boards']:
        raise ValueError(f'Gesamtzahl gültiger Bretter weicht ab: {output}')
    durations = np.array([float(r['inference_and_check_seconds']) for r in records])
    if not np.isfinite(durations).all() or (durations <= 0).any():
        raise ValueError(f'Ungültige Zeitmessung: {output}')
    return wrong, durations


def row(model, n, condition, wrong, durations=None):
    cells = len(wrong) * n**2
    return dict(model=model, size=n, boundary=condition, boards=len(wrong),
                valid_boards=int((wrong == 0).sum()), correct_cells=cells-int(wrong.sum()),
                cells=cells, median_ms=float(np.median(durations)*1000) if durations is not None else None,
                p90_ms=float(np.quantile(durations, .90)*1000) if durations is not None else None)


def csv_export(name, records):
    with (OUTPUT/name).open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def chart(groups):
    fig = Figure(figsize=(12, 6.3), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 1, sharex=True)
    indexes = np.arange(len(GROUPS))
    for i, (model, (label, _, color)) in enumerate(MODELS.items()):
        selected = [groups[model, n, c] for n, c in GROUPS]
        for ax, k, d in zip(axes, ('valid_boards', 'correct_cells'), ('boards', 'cells')):
            width = .8 / len(MODELS)
            ax.bar(indexes+(i-(len(MODELS)-1)/2)*width, [100*r[k]/r[d] for r in selected],
                   width=width*.95, color=color, label=label)
            ax.grid(axis='y', alpha=.23)
            ax.set_axisbelow(True)
    axes[0].set_ylabel('Gültige Vorgänger (%)')
    axes[1].set_ylabel('Richtige Folgezellen (%)')
    axes[1].set_ylim(0, 105)
    axes[1].set_xticks(indexes, [f'{n}×{n}\n{CONDITION_NAMES[c]}' for n, c in GROUPS])
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside upper center', ncols=2, frameon=False)
    fig.savefig(OUTPUT/'testergebnisse.png', dpi=160)


def rate(n, total):
    return f'{100*n/total:.2f} %'.replace('.', ',')


def integer(n):
    return f'{n:,}'.replace(',', '’')


def table(headings, rows):
    header = ''.join(f'<th scope="col">{html.escape(str(s))}</th>' for s in headings)
    body = ''.join('<tr>'+''.join(f'<td>{html.escape(str(value))}</td>' for value in values)+'</tr>'
                   for values in rows)
    return f'<div class="scroll"><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def main():
    global OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--leaky', type=Path, help='Modellordner des vollständigen Leaky-Laufs')
    parser.add_argument('--leaky-tests', type=Path, default=CNN/'testvergleich_leaky_seed42')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.leaky:
        TEST_ROOTS.update({model: CNN/'testvergleich_seed42' for model in MODELS})
        MODELS['life_12_leaky'] = ('Life Loss · 12 mit Maske · Leaky ReLU', args.leaky, '#9333a8')
        TEST_ROOTS['life_12_leaky'] = args.leaky_tests
    OUTPUT = args.output or (args.leaky_tests if args.leaky else OUTPUT)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows, density, timings, test_ids = [], [], {model: [] for model in MODELS}, set()
    for n, condition in GROUPS:
        folder = ROOT/'data_cnn_equal'/f'N{n}'/condition
        data = load_split(folder/'test.npz', condition, n, 'test')
        test_ids.update((n, condition, ident) for ident in data['target_id'])
        bands = density_bins(data['X'])
        for model in (*MODELS, ZERO):
            if model == ZERO:
                forward = step_batch(np.zeros_like(data['X']), CONDITIONS[condition])
                wrong = (forward != data['X']).sum(axis=(1, 2))
                durations = None
            else:
                wrong, durations = measure_group(model, MODELS[model][1], n, condition, data)
                timings[model].append(durations)
            rows.append(row(model, n, condition, wrong, durations))
            for band in np.unique(bands):
                density.append({**row(model, n, condition, wrong[bands == band]), 'band': int(band)})
    overview = []
    for model in (*MODELS, ZERO):
        selected = [r for r in rows if r['model'] == model]
        total = {key: sum(r[key] for r in selected) for key in ('boards', 'valid_boards', 'cells', 'correct_cells')}
        assert total['boards'] == len(test_ids)
        times = np.concatenate(timings[model]) if model in timings else None
        overview.append(dict(model=model, **total,
                             median_ms=float(np.median(times)*1000) if times is not None else None,
                             p90_ms=float(np.quantile(times, .90)*1000) if times is not None else None))

    sat_csv = ROOT/'auswertungen/sat/results_sat_measurements_w10/measurements.csv'
    sat = read_csv(sat_csv)
    sat_ids = {(int(r['n']), r['condition'], r['target_id']) for r in sat}
    sat_stats = None
    if len(sat) == len(sat_ids) and sat_ids == test_ids:
        sat_stats = dict(boards=len(sat), valid_boards=sum(
            r['status'] == 'SAT' and r['forward_validated'] == 'True' for r in sat),
            timeouts=sum(r['status'] == 'TIMEOUT' for r in sat),
            errors=sum(r['status'] == 'ERROR' for r in sat))

    csv_export('gruppen.csv', rows)
    csv_export('zieldichte.csv', density)
    csv_export('gesamt.csv', overview)
    save_json(OUTPUT/'summary.json', {'split': 'test', 'groups': rows, 'overall': overview, 'sat': sat_stats})
    groups = {(r['model'], r['size'], r['boundary']): r for r in rows}
    chart(groups)
    labels = {**{k: v[0] for k, v in MODELS.items()}, ZERO: 'Immer leer'}
    fmt_time = lambda x: '–' if x is None else f'{x:.3f}'.replace('.', ',')
    overall_table = table(
        ['Modell', 'Gültig / Testbretter', 'Gültig', 'Richtige Folgezellen', 'Median (ms)', 'P90 (ms)'],
        [[labels[r['model']], f'{integer(r["valid_boards"])} / {integer(r["boards"])}',
          rate(r['valid_boards'], r['boards']), rate(r['correct_cells'], r['cells']),
          fmt_time(r['median_ms']), fmt_time(r['p90_ms'])] for r in overview])
    detail = table(['Brett und Rand', 'Testbretter', *labels.values()],
                   [[f'{n}×{n} {CONDITION_NAMES[c]}', integer(groups[ZERO, n, c]['boards']),
                     *[rate(groups[m, n, c]['valid_boards'], groups[m, n, c]['boards']) for m in labels]]
                    for n, c in GROUPS])
    density_table = []
    for band in sorted({r['band'] for r in density}):
        bins = [[r for r in density if r['band'] == band and r['model'] == m] for m in labels]
        total = sum(r['boards'] for r in bins[0])
        interval = f'{band*10} bis unter {(band+1)*10} %' if band < 9 else '90 bis 100 %'
        density_table.append([interval, integer(total), *[rate(sum(r['valid_boards'] for r in b), total) for b in bins]])
    sat_text = ''
    if sat_stats:
        sat_text = (f'<h2>SAT Referenz</h2><p>Dieselben Ziel-IDs. CaDiCaL fand '
                    f'{integer(sat_stats["valid_boards"])} von {integer(sat_stats["boards"])} gültigen Vorgängern '
                    f'({rate(sat_stats["valid_boards"], sat_stats["boards"])}). '
                    f'{sat_stats["timeouts"]} Timeouts und {sat_stats["errors"]} Prozessfehler. '
                    'Der SAT-Lauf verwendete bis zu zehn parallele Worker.</p>')
    (OUTPUT/'bericht.html').write_text(f'''<!doctype html><html lang="de"><meta charset="utf-8">
<title>CNN Vergleich auf dem Testsplit</title>
<style>
body{{font:16px/1.55 system-ui;max-width:1170px;margin:2rem auto;padding:0 1rem;color:#172b43}}
table{{border-collapse:collapse;width:100%}}td,th{{padding:.5rem;text-align:left;border-bottom:1px solid #dbe2ec}}
thead,tr:nth-child(even){{background:#f3f6fa}}img{{width:100%}}.scroll{{overflow:auto}}
</style>
<h1>CNN Vergleich auf dem Testsplit</h1>
<p>{len(MODELS)} gespeicherte Modellvarianten. {integer(len(test_ids))} identische Testbretter. Schwelle 0,5 und exakte Vorwärtsprüfung.</p>
{overall_table}
<p>Zellgenauigkeit über alle Zielzellen. Grössere Bretter zählen mit entsprechend mehr Zellen.
CPU-Zeiten für Einzelbretter mit vier Threads, inklusive Schwelle und Vorwärtsprüfung. Modellladen und Training sind separate Aufwände.</p>
<h2>Gültige Vorgänger und richtige Folgezellen je Brettgrösse</h2>
<img src="testergebnisse.png" alt="Erfolgsquote und Zellgenauigkeit der Modellvarianten nach Grösse und Rand">
{detail}
<h2>Gültige Vorgänger nach Zieldichte</h2>
{table(['Zieldichte', 'Testbretter', *labels.values()], density_table)}
{sat_text}
<p><a href="gesamt.csv">Gesamtwerte</a> · <a href="gruppen.csv">Werte je Grösse und Rand</a> ·
<a href="zieldichte.csv">Werte je Dichteklasse</a></p></html>''', encoding='utf-8')
    print(OUTPUT/'bericht.html')
    for r in overview:
        print(labels[r['model']], r['valid_boards'], r['boards'], rate(r['valid_boards'], r['boards']),
              rate(r['correct_cells'], r['cells']), fmt_time(r['median_ms']))
    print('SAT:', sat_stats)


if __name__ == '__main__':
    main()
