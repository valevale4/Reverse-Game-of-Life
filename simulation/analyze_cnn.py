"""Vorhandene CNN-Testergebnisse pruefen und als gemeinsame Uebersicht darstellen."""
from __future__ import annotations
import argparse
import csv
import html
import json
from pathlib import Path
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from experiment_data import file_sha256, board_id, CONDITIONS
from gol.core import step_batch


def analyze(root):
    rows, runs = [], []
    for n in (5, 10, 15, 20):
        for condition in ('torus', 'fixed_live'):
            folder = root / f'N{n}' / condition
            report = folder / 'test_summary.json'
            if not report.exists():
                continue
            summary = json.loads(report.read_text(encoding='utf-8'))
            config = json.loads((folder / 'config.json').read_text(encoding='utf-8'))
            training = json.loads((folder / 'training_summary.json').read_text(encoding='utf-8'))
            history = json.loads((folder / 'history.json').read_text(encoding='utf-8'))
            if summary['checkpoint_sha256'] != file_sha256(folder / 'best.pt'):
                raise ValueError(f'Checkpoint stimmt nicht mit Bericht ueberein: {folder}')
            with np.load(folder / 'test_predictions.npz', allow_pickle=False) as data:
                X, pred, ids = data['X'], data['predecessor'], data['target_id']
            if X.shape != pred.shape or X.shape[1:] != (n, n) or not len(X):
                raise ValueError(f'Ungueltige Formen: {folder}')
            if not np.all((pred == 0) | (pred == 1)) or not np.all((X == 0) | (X == 1)):
                raise ValueError(f'Nichtbinaere Boards: {folder}')
            if not np.array_equal(ids, [board_id(board) for board in X]) or len(set(ids)) != len(ids):
                raise ValueError(f'Ungueltige Ziel-IDs: {folder}')
            wrong = (step_batch(pred, CONDITIONS[condition]) != X).sum(axis=(1, 2))
            verified = {'n': len(X), 'valid_boards': int((wrong == 0).sum()),
                        'validity': float((wrong == 0).mean()),
                        'mean_wrong_target_cells': float(wrong.mean()),
                        'target_cell_accuracy': float(1-wrong.mean()/(n*n))}
            for key, value in verified.items():
                if not np.isclose(value, summary['cnn'][key], rtol=0, atol=1e-12):
                    raise ValueError(f'Kennzahl {key} widerspricht Vorhersagen: {folder}')
            row = {'grid': n, 'condition': condition, 'test_boards': len(X),
                   'valid_boards': verified['valid_boards'],
                   'validity_percent': 100*verified['validity'],
                   'wrong_target_cells_mean': verified['mean_wrong_target_cells'],
                   'wrong_target_cells_percent': 100*(1-verified['target_cell_accuracy']),
                   'repeat_target_validity_percent': 100*summary['repeat_target_baseline']['validity'],
                   'zero_predecessor_validity_percent': 100*summary['zero_predecessor_baseline']['validity'],
                   'best_epoch': summary['checkpoint_epoch'], 'epochs_completed': training['epochs_completed'],
                   'training_seconds': training['training_seconds'],
                   'median_prediction_and_check_ms': 1000*summary['median_inference_and_check_seconds']}
            rows.append(row)
            runs.append((row, history, summary))
    if not rows:
        raise ValueError('Keine Testberichte gefunden. Zuerst run_cnn.py evaluate ausfuehren.')
    output = root / 'auswertung'
    output.mkdir(exist_ok=True)
    with (output / 'uebersicht.csv').open('w', newline='', encoding='utf-8-sig') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig = Figure(figsize=(12, 5.7), dpi=150, layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    colors = {'torus': '#2563eb', 'fixed_live': '#d97706'}
    for offset, condition in zip((-.18, .18), colors):
        selected = [r for r in rows if r['condition'] == condition]
        positions = [([5, 10, 15, 20].index(r['grid']) + offset) for r in selected]
        label = 'Torus' if condition == 'torus' else 'Fixed-Live'
        for ax, field in zip(axes, ('validity_percent', 'wrong_target_cells_percent')):
            bars = ax.bar(positions, [r[field] for r in selected], width=.34,
                          color=colors[condition], label=label)
            ax.bar_label(bars, labels=[f'{r[field]:.2f}' for r in selected], padding=3, fontsize=9)
    for ax, title, ylabel in zip(axes,
            ('Exakt gueltige Vorgaenger', 'Falsche Zielzellen nach einem Life-Schritt'),
            ('Anteil der Testboards (%)', 'Anteil der Zielzellen (%)')):
        ax.set(title=title, ylabel=ylabel, xlabel='Gridgroesse', xticks=range(4),
               xticklabels=['5×5', '10×10', '15×15', '20×20'])
        ax.margins(y=.22)
        ax.set_ylim(bottom=0)
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='y', alpha=.2)
        ax.legend(frameon=False)
    fig.suptitle('CNN-Testauswertung · ein Kandidat pro Ziel · Seed 42', fontsize=16)
    fig.savefig(output / 'testergebnisse.png')
    fig.savefig(output / 'testergebnisse.svg')

    curves = Figure(figsize=(15, 7.7), dpi=140, layout='constrained')
    FigureCanvasAgg(curves)
    axes = curves.subplots(2, 4, squeeze=False)
    for row, history, _ in runs:
        ax = axes[0 if row['condition'] == 'torus' else 1, [5, 10, 15, 20].index(row['grid'])]
        ax.plot([h['epoch'] for h in history], [100*h['validity'] for h in history], color=colors[row['condition']])
        ax.axvline(row['best_epoch'], color='#64748b', linestyle='--', linewidth=1)
        ax.set(title=f'{row["grid"]}×{row["grid"]} · {"Torus" if row["condition"] == "torus" else "Fixed-Live"}',
               xlabel='Epoche', ylabel='Gueltige Validation-Boards (%)')
        ax.set_ylim(bottom=0)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(alpha=.2)
    curves.suptitle('Modellauswahl auf Validation · gestrichelt: gewaehlte Epoche', fontsize=16)
    curves.savefig(output / 'validationsverlauf.png')

    def table(headers, values):
        return '<table><thead><tr>'+''.join(f'<th>{html.escape(h)}</th>' for h in headers)+'</tr></thead><tbody>'+''.join(
            '<tr>'+''.join(f'<td>{html.escape(str(v))}</td>' for v in row)+'</tr>' for row in values)+'</tbody></table>'
    main_table = table(['Grid', 'Rand', 'Testboards', 'Gültige Vorgänger', 'Erfolg (%)', 'Falsche Zielzellen / Board'],
        [[f'{r["grid"]}×{r["grid"]}', 'Torus' if r['condition']=='torus' else 'Fixed-Live', r['test_boards'],
          r['valid_boards'], f'{r["validity_percent"]:.2f}', f'{r["wrong_target_cells_mean"]:.2f}'] for r in rows])
    details = table(['Grid / Rand', 'CNN (%)', 'Ziel als Vorgänger (%)', 'Toter Vorgänger (%)',
                     'Beste Epoche / gesamt', 'Training (s)', 'Vorhersage + Prüfung (ms, Median)'],
        [[f'{r["grid"]} / {r["condition"]}', f'{r["validity_percent"]:.2f}',
          f'{r["repeat_target_validity_percent"]:.2f}', f'{r["zero_predecessor_validity_percent"]:.2f}',
          f'{r["best_epoch"]} / {r["epochs_completed"]}', f'{r["training_seconds"]:.1f}',
          f'{r["median_prediction_and_check_ms"]:.3f}'] for r in rows])
    densities = ''
    for row, _, summary in runs:
        densities += f'<h3>{row["grid"]}×{row["grid"]} · {html.escape(row["condition"])}</h3>'
        densities += table(['Tatsächliche Zieldichte', 'Testboards', 'Erfolg (%)'],
            [[f'[{d["lower"]:.1f}, {d["upper"]:.1f}{"]" if d["upper"]==1 else ")"}', d['n'],
              '–' if d['validity'] is None else f'{100*d["validity"]:.2f}'] for d in summary['density_groups']])
    document = '''<!doctype html><html lang="de"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CNN-Auswertung – Reverse Game of Life</title><style>
body{font:16px/1.6 system-ui,sans-serif;color:#172b4d;background:#fff;max-width:1200px;margin:40px auto;padding:0 24px}
h1,h2,h3{line-height:1.25}h2{margin-top:48px}img{width:100%;height:auto}table{border-collapse:collapse;width:100%;margin:20px 0;font-size:14px}
th,td{border-bottom:1px solid #d8e0ec;padding:10px;text-align:right}th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}
.scroll{overflow-x:auto}summary{cursor:pointer}a{color:#2563eb}@media print{body{margin:0}details{display:block}h2{break-before:auto}}
</style><h1>CNN-Auswertung · Reverse Game of Life</h1>
<p>Vorhandene Trainings- und Testergebnisse. Die gespeicherten binären Vorhersagen wurden erneut mit der Referenz-Engine vorwärts geprüft;
Ziel-IDs, Checkpoint-Hashes und die Hauptkennzahlen stimmen mit den Berichten überein.</p>
<p><strong>Erfolg bedeutet:</strong> Ein vorhergesagter Vorgänger erzeugt nach genau einem Life-Schritt exakt das Zielboard.
Abweichungen vom ursprünglich gespeicherten Vorgänger sind dabei erlaubt.</p>
<h2>Testergebnisse</h2>'''+main_table+'''<img src="testergebnisse.png" alt="Erfolgsrate und Anteil falscher Zielzellen nach Gridgrösse und Randbedingung">
<p>Die Zellfehlerrate rechts ist auf die Boardgrösse normiert. Wenige falsche Zellen reichen bereits aus, damit ein Board insgesamt ungültig ist.
Unterschiedliche Zielverteilungen und nur ein Trainingsseed begrenzen die Interpretation von Grössen- und Randeffekten.</p>
<h2>Referenzen und Aufwand</h2>'''+details+'''<p>Referenzen liefern das Zielboard selbst bzw. ein vollständig totes Board als Vorgänger.
Zeiten für das CNN enthalten die Vorhersage eines Boards und die anschliessende Life-Prüfung, jedoch kein Modellladen und kein Training.
Ein direkter Laufzeitvergleich mit parallel gemessenen SAT-Läufen erfordert gleiche Messbedingungen.</p>
<h2>Wie wurde das Modell ausgewählt?</h2><img src="validationsverlauf.png" alt="Validationsgültigkeit über die Epochen für alle acht Modelle">
<p>Auswahl anhand der Validation, danach separate Testbewertung. Bei gleicher Gültigkeitsrate entscheiden weniger falsche Zielzellen,
danach kleinerer Validation-BCE. Eine spätere Verbesserung nach Einsicht in diese Tests ist als explorativ zu kennzeichnen.</p>
<h2>Erfolg nach tatsächlicher Zieldichte</h2><details><summary>Alle Dichteklassen mit Fallzahlen anzeigen</summary>'''+densities+'''</details>
<h2>Wo liegen die Einzelheiten?</h2><p>Eine Zeile je Testboard: <code>N…/Rand/test_records.csv</code>.
Ziele und vorhergesagte Vorgänger: <code>test_predictions.npz</code>. Lernkurven: <code>history.json</code>.
Die Datei <code>training_summary.json</code> wird vor der separaten Testauswertung geschrieben;
das dortige <code>test_evaluated: false</code> beschreibt nur den damaligen Trainingsabschluss.</p>
<p><a href="uebersicht.csv">Zusammenfassung als CSV</a> · <a href="testergebnisse.svg">Testdiagramm als SVG</a></p></html>'''
    (output / 'bericht.html').write_text(document, encoding='utf-8')
    print(output / 'bericht.html')
    for row in rows:
        print(f'N{row["grid"]}/{row["condition"]}: {row["valid_boards"]}/{row["test_boards"]} = {row["validity_percent"]:.2f}%')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default='auswertungen/cnn/results_cnn_seed42')
    analyze(Path(parser.parse_args().input).resolve())
