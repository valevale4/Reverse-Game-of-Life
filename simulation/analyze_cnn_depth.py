"""Compare Life-Loss depth or input-mask variants on the same validation boards."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from experiment_data import CONDITIONS, density_bins, file_sha256, load_split
from gol.cnn import ReverseCNN, probabilities
from run_cnn import errors


ROOT = Path(__file__).resolve().parent
CNN = ROOT / 'auswertungen/cnn'
SIZES = (5, 10, 15, 20)
NAMES = {'torus': 'Torus', 'fixed_live': 'Fixed Live'}
COLORS = ('#176f63', '#285eac')
DEPTH_MODELS = {6: (6, True), 12: (12, True)}
MASK_MODELS = {'ohne': (12, False), 'mit': (12, True)}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def compare_pair(n, condition, runs, data_root, models=DEPTH_MODELS, activations=None):
    first, second = models
    paths = {variant: run / f'N{n}' / condition for variant, run in runs.items()}
    cfg = {variant: read_json(path/'config.json') for variant, path in paths.items()}
    for key in ('n', 'condition', 'sources', 'split_counts', 'objective', 'width', 'lr',
                'seed', 'epochs', 'patience', 'batch_size', 'binary_weight', 'device',
                'threads', 'torch_version', 'train_count', 'density_plan_sha256'):
        if cfg[first][key] != cfg[second][key]:
            raise ValueError(f'N{n}/{condition}: unterschiedliche Einstellungen ({key})')
    if not np.array_equal(*(np.load(paths[v]/'train_indices.npy') for v in models)):
        raise ValueError(f'N{n}/{condition}: unterschiedliche Trainingsauswahl')

    data_path = data_root / f'N{n}' / condition / 'validation.npz'
    digest = file_sha256(data_path)
    if digest != cfg[first]['sources']['validation']:
        raise ValueError(f'Validation seit Training verändert: {data_path}')
    target = load_split(data_path, condition, n, 'validation')['X']
    bins = density_bins(target)
    counts, density, history, validity = [], [], {}, {}
    for variant, path in paths.items():
        depth, use_mask = models[variant]
        config = cfg[variant]
        if (config['n'], config['condition'], config['depth'], config['objective']) != (n, condition, depth, 'rule'):
            raise ValueError(f'Unpassendes Modell: {path}')
        if config.get('use_mask', True) != use_mask:
            raise ValueError(f'Unpassende Maskeneinstellung: {path}')
        expected = activations[variant] if activations else 'relu'
        if config.get('activation', 'relu') != expected:
            raise ValueError(f'Unpassende Aktivierung: {path}')
        if expected == 'leaky_relu' and config.get('negative_slope') != .01:
            raise ValueError(f'Unpassende Leaky-Steigung: {path}')
        checkpoint = torch.load(path/'best.pt', map_location='cpu', weights_only=True)
        if checkpoint['config'] != config:
            raise ValueError(f'Checkpoint und Konfiguration stimmen nicht überein: {path}')
        model = ReverseCNN(condition, config['width'], depth, use_mask=use_mask,
                           activation=config.get('activation', 'relu'),
                           negative_slope=config.get('negative_slope', 0.01))
        model.load_state_dict(checkpoint['state_dict'])
        pred = (probabilities(model, target, config['batch_size']) >= .5).astype(np.uint8)
        wrong = errors(pred, target, condition)
        valid = wrong == 0
        validity[variant] = valid
        history[variant] = read_json(path/'history.json')
        summary = read_json(path/'training_summary.json')
        if int(valid.sum()) != checkpoint['validation']['valid_boards']:
            raise ValueError(f'Neu berechnete Quote weicht vom Checkpoint ab: {path}')
        counts.append(dict(n=n, condition=condition, variant=variant, depth=depth,
                           use_mask=use_mask, boards=len(valid),
                           valid=int(valid.sum()), validity=float(valid.mean()),
                           wrong_cells=float(wrong.mean()), parameters=config['parameters'],
                           best_epoch=checkpoint['epoch'], epochs=summary['epochs_completed'],
                           updates=summary['epochs_completed'] *
                           ((config['split_counts']['train'] + config['batch_size'] - 1) // config['batch_size']),
                           training_seconds=summary['training_seconds'],
                           validation_sha256=digest, checkpoint_sha256=file_sha256(path/'best.pt')))
        for band in np.unique(bins):
            mask = bins == band
            density.append(dict(n=n, condition=condition, variant=variant, depth=depth,
                                use_mask=use_mask, band=int(band),
                                boards=int(mask.sum()), valid=int(valid[mask].sum()),
                                validity=float(valid[mask].mean()), wrong_cells=float(wrong[mask].mean())))
    paired = (int((validity[first] & ~validity[second]).sum()),
              int((~validity[first] & validity[second]).sum()))
    return counts, density, history, paired


def plot_history(histories, counts, output, labels):
    fig = Figure(figsize=(12, 3.1 * len(histories)), layout='constrained')
    FigureCanvasAgg(fig)
    axes = fig.subplots(len(histories), 2, squeeze=False)
    by_run = {(r['n'], r['condition'], r['variant']): r for r in counts}
    for ((n, condition), history), (left, right) in zip(histories.items(), axes):
        for (variant, epochs), color in zip(history.items(), COLORS):
            best = by_run[n, condition, variant]['best_epoch']
            for ax, key, scale in ((left, 'validity', 100), (right, 'mean_wrong_target_cells', 1)):
                x = [r['epoch'] for r in epochs]
                y = [scale*r[key] for r in epochs]
                ax.plot(x, y, label=labels[variant], color=color)
                ax.scatter(best, y[x.index(best)], color=color, zorder=3, s=26)
                ax.grid(alpha=.22)
                ax.set(xlabel='Epoche')
        left.set(title=f'{n} × {n} · {NAMES[condition]}', ylabel='Exakt gültig (%)')
        right.set(title='Fehler nach einem Life-Schritt', ylabel='Falsche Zielzellen je Brett')
    axes[0, 0].legend()
    fig.savefig(output/'lernkurven.png', dpi=130)


def write_report(counts, paired, density, output, labels, title, design):
    first, second = labels
    a_label, b_label = labels.values()
    lookup = {(r['n'], r['condition'], r['variant']): r for r in counts}
    pct = lambda x: f'{100*x:.2f} %'.replace('.', ',')
    lines = []
    for (n, condition), changes in paired.items():
        a, b = lookup[n, condition, first], lookup[n, condition, second]
        lines.append(
            f'<tr><th>{n} × {n} · {NAMES[condition]}</th><td>{a["boards"]}</td>'
            f'<td>{a["valid"]} / {pct(a["validity"])}</td><td>{b["valid"]} / {pct(b["validity"])}</td>'
            f'<td>{changes[0]} / {changes[1]}</td>'
            f'<td>{a["wrong_cells"]:.2f} / {b["wrong_cells"]:.2f}</td>'
            f'<td>{a["best_epoch"]} / {b["best_epoch"]}</td><td>{a["epochs"]} / {b["epochs"]}</td></tr>')
    for variant in labels:
        group = [r for r in counts if r['variant'] == variant]
        assert len(group) == len(paired)
    total = sum(r['boards'] for r in counts if r['variant'] == first)
    totals = {v: sum(r['valid'] for r in counts if r['variant'] == v) for v in labels}
    density_rows = {(r['n'], r['condition'], r['variant'], r['band']): r for r in density}
    detail = []
    for n, condition in paired:
        rows = []
        for band in range(10):
            if (n, condition, first, band) not in density_rows:
                continue
            a, b = (density_rows[n, condition, v, band] for v in labels)
            rows.append(f'<tr><th>{band*10}–{(band+1)*10} %</th><td>{a["boards"]}</td>'
                        f'<td>{a["valid"]} / {pct(a["validity"])}</td>'
                        f'<td>{b["valid"]} / {pct(b["validity"])}</td></tr>')
        detail.append(f'<h3>{n} × {n} · {NAMES[condition]}</h3><table><tr><th>Zieldichte</th>'
                      f'<th>Bretter</th><th>{a_label}</th><th>{b_label}</th></tr>'
                      + ''.join(rows) + '</table>')
    status = 'Vollständiger Vergleich' if len(paired) == 8 else f'Zwischenstand · {len(paired)} von 8 Paaren'
    (output/'bericht.html').write_text(f'''<!doctype html><html lang="de"><meta charset="utf-8">
<title>{title}</title><style>
body{{font:16px/1.5 system-ui;max-width:1180px;margin:2rem auto;padding:0 1rem;color:#172b43}}
table{{border-collapse:collapse;width:100%}}th,td{{padding:.5rem;text-align:left;border-bottom:1px solid #dbe2ec}}
tr:nth-child(even){{background:#f4f7fa}}img{{width:100%}}.scroll{{overflow:auto}}
</style><h1>{title}</h1>
<p><strong>{status}</strong> · Life Loss · 8’099 Trainingsbretter je Modell · Seed 42</p>
<p>{a_label}: <strong>{totals[first]:,} von {total:,} · {pct(totals[first]/total)}</strong>.
{b_label}: <strong>{totals[second]:,} von {total:,} · {pct(totals[second]/total)}</strong>.</p>
<p>{design} Beide Modelle verwenden zusätzlich eine 1×1-Ausgabefaltung.
Schwelle 0,5 und exakte Vorwärtsprüfung auf denselben Validierungsbrettern.</p>
<div class="scroll"><table><tr><th>Brett und Rand</th><th>Bretter</th><th>{a_label} gültig</th><th>{b_label} gültig</th>
<th>Nur {a_label} / nur {b_label}</th><th>Falsche Zielzellen Ø</th><th>Beste Epoche</th><th>Epochen</th></tr>
{''.join(lines)}</table></div>
<p>Maximal 100 Epochen, Abbruch nach 15 Epochen ohne Verbesserung. 64 Gewichtsupdates pro Epoche.
Die aufgezeichneten Trainingszeiten stammen aus unterschiedlichen Auslastungssituationen.</p>
<h2>Lernkurven</h2><img src="lernkurven.png" alt="Validierungsquote und falsche Zielzellen je Epoche. Punkte markieren gespeicherte Checkpoints.">
<h2>Erfolg nach Zieldichte</h2>{''.join(detail)}
<p><a href="vergleich.csv">Vergleichsdaten</a> · <a href="dichte.csv">Dichtedaten</a></p></html>''', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--six', type=Path, default=CNN/'results_cnn_depth6_seed42')
    parser.add_argument('--twelve', type=Path, default=CNN/'results_cnn_rule_comparison_seed42/rule_all')
    parser.add_argument('--without-mask', type=Path, help='Vergleich bei zwölf Schichten mit und ohne Maske')
    parser.add_argument('--leaky', type=Path, help='Zwölf Schichten mit Maske: ReLU gegen Leaky ReLU')
    parser.add_argument('--data', type=Path, default=ROOT/'data_cnn_equal')
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.leaky and args.without_mask:
        parser.error('--leaky und --without-mask nicht kombinieren')
    torch.set_num_threads(args.threads)
    activations = None
    if args.leaky:
        runs = {'relu': args.twelve, 'leaky': args.leaky}
        models = {'relu': (12, True), 'leaky': (12, True)}
        activations = {'relu': 'relu', 'leaky': 'leaky_relu'}
        labels = {'relu': 'ReLU', 'leaky': 'Leaky ReLU'}
        title = 'ReLU und Leaky ReLU auf derselben Validierung'
        design = 'Gleiche Architektur mit zwölf Schichten und Maske; Leaky ReLU mit Steigung 0,01.'
        output = args.leaky/'vergleich_relu_leaky'
    elif args.without_mask:
        runs = {'ohne': args.without_mask, 'mit': args.twelve}
        models = MASK_MODELS
        labels = {'ohne': 'Ohne Maske', 'mit': 'Mit Maske'}
        title = 'Zwölf Faltungsschichten mit und ohne Maske'
        design = '102’081 gegenüber 102’369 Parametern. Der zweite Eingabekanal entfällt.'
        output = args.without_mask/'vergleich_maske'
    else:
        runs = {6: args.six, 12: args.twelve}
        models = DEPTH_MODELS
        labels = {6: '6 Schichten', 12: '12 Schichten'}
        title = 'Sechs und zwölf Faltungsschichten im Vergleich'
        design = '46’881 gegenüber 102’369 Parametern.'
        output = args.six/'vergleich_6_gegen_12'
    counts, density, histories, paired = [], [], {}, {}
    for n in SIZES:
        for condition in CONDITIONS:
            if not all((run/f'N{n}'/condition/'training_summary.json').is_file() for run in runs.values()):
                continue
            group, detail, history, changes = compare_pair(n, condition, runs, args.data, models, activations)
            counts.extend(group)
            density.extend(detail)
            histories[n, condition] = history
            paired[n, condition] = changes
    if not paired:
        parser.error('Noch kein vollständiges Modellpaar vorhanden.')
    output.mkdir(exist_ok=True)
    for name, rows in [('vergleich.csv', counts), ('dichte.csv', density)]:
        with (output/name).open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    plot_history(histories, counts, output, labels)
    write_report(counts, paired, density, output, labels, title, design)
    print(output/'bericht.html', flush=True)


if __name__ == '__main__':
    main()
