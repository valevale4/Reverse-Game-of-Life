"""Kontrollierter Vergleich: Life-Loss, Datenmenge und Zieldichte; nur Validation."""
from __future__ import annotations
import argparse
import csv
import html
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from experiment_data import CONDITIONS, file_sha256, load_split, save_json
from gol.cnn import ReverseCNN, probabilities
from gol.core import step_batch

VARIANTS = {'baseline': 'Bisheriges BCE-Modell', 'rule_all': 'Life-Loss · alle Daten',
            'rule_matched': 'Life-Loss · gleiche Menge', 'rule_density': 'Life-Loss · Dichte begrenzt'}


def compare(args, plan):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    rows, records = [], []
    for n in args.sizes:
        for condition in args.conditions:
            folder = Path(args.input)/f'N{n}'/condition
            payload = load_split(folder/'validation.npz', condition, n, 'validation')
            X = payload['X']
            selected = X.mean(axis=(1, 2)) < plan['maximum_target_density_exclusive'][condition]
            paths = {'baseline': Path(args.baseline)/f'N{n}'/condition,
                     **{v: Path(args.output_dir)/v/f'N{n}'/condition for v in args.variants}}
            for variant, path in paths.items():
                if not (path/'training_summary.json').exists():
                    continue
                checkpoint = torch.load(path/'best.pt', map_location=args.device, weights_only=True)
                config = checkpoint['config']
                training = json.loads((path/'training_summary.json').read_text(encoding='utf-8'))
                if config['n'] != n or config['condition'] != condition or config['sources']['validation'] != file_sha256(folder/'validation.npz'):
                    raise ValueError(f'Validation oder Modell passt nicht: {path}')
                model = ReverseCNN(condition, config['width'], config['depth'],
                                   use_mask=config.get('use_mask', True),
                                   activation=config.get('activation', 'relu'),
                                   negative_slope=config.get('negative_slope', 0.01)).to(args.device)
                model.load_state_dict(checkpoint['state_dict'])
                p = probabilities(model, X, args.batch_size, args.device)
                wrong = (step_batch((p >= .5).astype(np.uint8), CONDITIONS[condition]) != X).sum(axis=(1, 2))
                row = {'variant': variant, 'n': n, 'condition': condition,
                       'training_samples': config['split_counts']['train'],
                       'seed': config['seed'], 'epoch': checkpoint['epoch'],
                       'epochs_completed': training['epochs_completed'], 'maximum_epochs': config['epochs'],
                       'checkpoint_sha256': file_sha256(path/'best.pt'),
                       'validation_sha256': config['sources']['validation']}
                for label, mask in [('all', np.ones(len(X), dtype=bool)),
                                    ('inside', selected), ('outside', ~selected)]:
                    row[label+'_n'] = int(mask.sum())
                    row[label+'_valid'] = int((wrong[mask] == 0).sum())
                    row[label+'_validity'] = float((wrong[mask] == 0).mean()) if mask.any() else None
                    row[label+'_wrong_cells'] = float(wrong[mask].mean()) if mask.any() else None
                rows.append(row)
                records.extend({'variant': variant, 'n': n, 'condition': condition,
                                'target_id': str(identifier), 'inside_density_range': bool(inside),
                                'wrong_cells': int(error), 'valid': bool(error == 0)}
                               for identifier, inside, error in zip(payload['target_id'], selected, wrong))
    output = Path(args.output_dir)/'validation_comparison'
    output.mkdir(parents=True, exist_ok=True)
    save_json(output/'summary.json', {'evaluation_split': 'validation', 'exploratory': True,
              'density_plan_sha256': file_sha256(args.plan), 'runs': rows})
    for name, data in [('summary.csv', rows), ('validation_records.csv', records)]:
        if data:
            with (output/name).open('w', newline='', encoding='utf-8-sig') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(data[0]))
                writer.writeheader()
                writer.writerows(data)
    fig = Figure(figsize=(13, 8), dpi=140, layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(args.conditions), 2, squeeze=False)
    colors = ['#64748b', '#2563eb', '#d97706', '#0f766e']
    for i, condition in enumerate(args.conditions):
        for j, population in enumerate(('all', 'inside')):
            ax = axes[i, j]
            for k, (variant, label) in enumerate(VARIANTS.items()):
                values = [next((r[population+'_validity'] for r in rows if
                            r['variant'] == variant and r['n'] == n and r['condition'] == condition), None)
                          for n in args.sizes]
                ax.bar(np.arange(len(args.sizes))+(k-1.5)*.19,
                       [np.nan if v is None else 100*v for v in values], width=.18, color=colors[k], label=label)
            ax.set(title=f'{condition} · {"gesamte Validation" if population == "all" else "gemeinsamer Dichtebereich"}',
                   ylabel='Gueltige Vorgaenger (%)', xlabel='Gridgroesse',
                   xticks=np.arange(len(args.sizes)), xticklabels=[str(n) for n in args.sizes])
            ax.set_ylim(0, 100)
            ax.grid(axis='y', alpha=.2)
            ax.set_axisbelow(True)
            ax.spines[['top', 'right']].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncols=2, frameon=False)
    fig.suptitle('Explorativer CNN-Vergleich · identische Validation · keine Testauswertung', fontsize=15)
    fig.savefig(output/'comparison.png')
    table = '<table><tr><th>Grid / Rand</th><th>Variante</th><th>Training</th><th>Epoche gewählt / trainiert</th><th>Gesamt (%)</th><th>Im Dichtebereich (%)</th><th>Ausserhalb (%)</th></tr>'
    for r in rows:
        rates = ['–' if r[k+'_validity'] is None else f'{100*r[k+"_validity"]:.2f} ({r[k+"_valid"]}/{r[k+"_n"]})'
                 for k in ('all', 'inside', 'outside')]
        cells = [f'{r["n"]} / {r["condition"]}', VARIANTS[r['variant']], r['training_samples'],
                 f'{r["epoch"]} / {r["epochs_completed"]}', *rates]
        table += '<tr>'+''.join(f'<td>{html.escape(str(c))}</td>' for c in cells)+'</tr>'
    table += '</table>'
    document = '''<!doctype html><html lang="de"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>CNN-Vergleich auf Validation</title><style>body{font:16px/1.6 system-ui;color:#172b4d;max-width:1250px;margin:36px auto;padding:0 24px}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:9px;border-bottom:1px solid #d8e0ec}img{max-width:100%}.scroll{overflow-x:auto}</style>
<h1>Regelbasiertes CNN und Dichtebegrenzung</h1><p>Explorativer Vergleich auf denselben Validation-Zielen. Es wurde kein neuer Test ausgewertet.
Alle Modelle werden anhand der gesamten Validation gewählt. Die Dichtegrenze filtert ausschliesslich Trainingsdaten.</p>
<p><strong>Vergleiche:</strong> Bisheriges BCE-Modell gegen Life-Loss mit allen Daten: geändertes Lernziel.
Life-Loss mit allen Daten gegen gleiche Menge: Einfluss der Datenmenge.
Gleiche Menge gegen begrenzte Dichte: Einfluss der Trainingsverteilung.</p>
<p>Die Kontrollvariante und die Dichtevariante haben gleich viele Trainingsbeispiele. Die Dichtebegrenzung entfernt keine Mehrdeutigkeit.
Die Grenzen stammen aus der explorativen SAT-Auswahlregel und sind keine garantierten Lösbarkeitsgrenzen.</p>'''
    document += '<p>Obere exklusive Zieldichten: '+html.escape(str(plan['maximum_target_density_exclusive']))+'</p>'
    budgets = sorted({r['maximum_epochs'] for r in rows})
    if len(budgets) > 1:
        document += '<p><strong>Unterschiedliche Trainingsbudgets vorhanden: '+html.escape(str(budgets))+' maximale Epochen. Kurze Probeläufe sind nicht als fairer Qualitätsvergleich zur vollständig trainierten Referenz zu interpretieren.</strong></p>'
    document += '<div class="scroll">'+table+'</div><img src="comparison.png" alt="Gueltigkeitsraten der Varianten auf Validation">'
    document += ('<p>Einträge ohne abgeschlossenen Trainingslauf werden ausgelassen. Die Zahl in Klammern gibt gültige / untersuchte Boards an. '
                 'Bei kurzen Probeläufen sind dies technische Zwischenstände, keine abschliessenden Qualitätsaussagen.</p>')
    document += '<p><a href="summary.csv">Übersicht CSV</a> · <a href="validation_records.csv">Einzelergebnisse CSV</a></p></html>'
    (output/'bericht.html').write_text(document, encoding='utf-8')
    print(output/'bericht.html', flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default='data_cnn_equal')
    parser.add_argument('--plan', default='auswertungen/cnn/cnn_rule_experiment/density_plan.json')
    parser.add_argument('--baseline', default='auswertungen/cnn/results_cnn_seed42')
    parser.add_argument('--output-dir', default='auswertungen/cnn/results_cnn_rule_comparison_seed42')
    parser.add_argument('--sizes', nargs='+', type=int, default=[5, 10, 15, 20])
    parser.add_argument('--conditions', nargs='+', choices=list(CONDITIONS), default=list(CONDITIONS))
    parser.add_argument('--variants', nargs='+', choices=['rule_all', 'rule_matched', 'rule_density'],
                        default=['rule_all', 'rule_matched', 'rule_density'])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--binary-weight', type=float, default=.01)
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--compare-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    plan = json.loads(Path(args.plan).read_text(encoding='utf-8'))
    root = Path(args.output_dir)
    if not args.compare_only:
        for entry in plan['training_counts']:
            if entry['n'] in args.sizes and entry['condition'] in args.conditions:
                source = Path(args.input)/f'N{entry["n"]}'/entry['condition']/'train.npz'
                if file_sha256(source) != entry['train_sha256']:
                    raise ValueError(f'Trainingsdaten seit Dichteplanung veraendert: {source}')
        root.mkdir(parents=True, exist_ok=True)
        manifest = vars(args).copy()
        manifest.update(density_plan_sha256=file_sha256(args.plan),
                        runner_sha256=file_sha256(__file__),
                        train_code_sha256=file_sha256(Path(__file__).with_name('run_cnn.py')),
                        rule_sha256=file_sha256(Path(__file__).parent/'gol/differentiable_life.py'),
                        dependencies_sha256={name: file_sha256(Path(__file__).parent/name) for name in
                            ('gol/core.py', 'gol/cnn.py', 'experiment_data.py', 'cnn_monitor.py')})
        path = root/'experiment.json'
        if path.exists() and json.loads(path.read_text(encoding='utf-8')) != manifest:
            raise ValueError('Abweichende Versuchseinstellungen. Neuen Ergebnisordner verwenden.')
        save_json(path, manifest)
        for variant in args.variants:
            for n in args.sizes:
                for condition in args.conditions:
                    output = root/variant/f'N{n}'/condition
                    if (output/'training_summary.json').exists():
                        print(f'Abgeschlossen, bleibt erhalten: {output}', flush=True)
                        continue
                    if output.exists():
                        raise ValueError(f'Unvollstaendiges Training: {output}. Neuen Ausgabeordner verwenden; kein Trainings-Resume.')
                    cmd = [sys.executable, str(Path(__file__).with_name('run_cnn.py')), 'train',
                           '--objective', 'rule', '--input', args.input, '--sizes', str(n),
                           '--conditions', condition, '--output-dir', str(root/variant),
                           '--epochs', str(args.epochs), '--patience', str(args.patience),
                           '--seed', str(args.seed), '--batch-size', str(args.batch_size),
                           '--device', args.device, '--threads', str(args.threads),
                           '--binary-weight', str(args.binary_weight)]
                    if variant != 'rule_all':
                        cmd += ['--train-count', str(plan['matched_train_count'])]
                    if variant == 'rule_density':
                        cmd += ['--density-plan', args.plan]
                    if args.live:
                        cmd.append('--live')
                    subprocess.run(cmd, check=True)
            # Schon nach jeder Variante eine aktualisierte Uebersicht erzeugen.
            compare(args, plan)
    else:
        compare(args, plan)


if __name__ == '__main__':
    main()
