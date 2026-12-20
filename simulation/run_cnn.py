"""Getrenntes CNN-Training und abschliessende Testauswertung. Siehe CNN_KONZEPT.md."""
from __future__ import annotations

import argparse
import csv
import platform
import random
import time
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from experiment_data import (CONDITIONS, discover, load_split, file_sha256,
                             save_json, density_bins)
from gol.core import step_batch
from gol.cnn import ReverseCNN, probabilities
from cnn_monitor import write_progress, record_epoch
from gol.differentiable_life import rule_loss


def subset_payload(payload, indices):
    return {key: value[indices] if isinstance(value, np.ndarray) and value.ndim > 0
            and len(value) == len(payload['X']) else value for key, value in payload.items()}


def training_selection(data, args, condition):
    """Nur Training filtern, Validation/Test bleiben identisch."""
    indices = np.arange(len(data['train']['X']))
    maximum, plan_hash = None, None
    plan_path = getattr(args, 'density_plan', None)
    if plan_path:
        import json
        plan = json.loads(Path(plan_path).read_text(encoding='utf-8'))
        maximum = float(plan['maximum_target_density_exclusive'][condition])
        if not np.isfinite(maximum) or not 0 < maximum <= 1:
            raise ValueError('Dichtegrenze muss endlich, > 0 und <= 1 sein')
        density = data['train']['X'].mean(axis=(1, 2))
        indices = indices[density < maximum]
        plan_hash = file_sha256(plan_path)
    if not len(indices):
        raise ValueError('Dichtefilter laesst keine Trainingsbeispiele uebrig')
    limit = getattr(args, 'train_count', None)
    if limit is not None:
        from experiment_data import stratified_indices
        indices = indices[stratified_indices(data['train']['X'][indices], limit, args.seed)]
    data['train'] = subset_payload(data['train'], indices)
    return indices, maximum, plan_hash


def checked_splits(folder, condition, n):
    data = {s: load_split(folder / f'{s}.npz', condition, n, s)
            for s in ('train', 'validation', 'test')}
    seen = set()
    for name, payload in data.items():
        if not len(payload['X']):
            raise ValueError(f'Leerer Split: {name}')
        ids = set(payload['target_id'])
        if seen & ids:
            raise ValueError(f'Zielueberschneidung zwischen Splits: {folder}/{name}')
        seen.update(ids)
    return data


def errors(pred, target, condition):
    return (step_batch(pred, CONDITIONS[condition]) != target).sum(axis=(1, 2))


def score(pred, payload, condition):
    wrong = errors(pred, payload['X'], condition)
    return {'n': len(pred), 'valid_boards': int((wrong == 0).sum()),
            'validity': float((wrong == 0).mean()),
            'mean_wrong_target_cells': float(wrong.mean()),
            'target_cell_accuracy': float(1 - wrong.mean() / pred.shape[1] ** 2),
            'predecessor_label_cell_accuracy': float((pred == payload['y']).mean())}


def train(args, folder, condition, n, output):
    existed = output.exists()
    try:
        return _train(args, folder, condition, n, output)
    except BaseException as exc:
        if not existed and (output / 'progress.json').exists():
            write_progress(output, status='interrupted' if isinstance(exc, KeyboardInterrupt)
                           else 'failed', message=str(exc))
        raise


def _train(args, folder, condition, n, output):
    data = checked_splits(folder, condition, n)
    original_train_count = len(data['train']['X'])
    train_indices, density_maximum, density_plan_hash = training_selection(data, args, condition)
    output.mkdir(parents=True, exist_ok=False)
    write_progress(output, status='initializing', n=n, condition=condition)
    if getattr(args, 'live', False):
        subprocess.Popen([sys.executable, str(Path(__file__).with_name('view_cnn_training.py')),
                          str(output.resolve())])
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    use_mask = getattr(args, 'use_mask', True)
    activation = getattr(args, 'activation', 'relu')
    negative_slope = getattr(args, 'negative_slope', 0.01)
    model = ReverseCNN(condition, args.width, args.depth, use_mask=use_mask,
                       activation=activation, negative_slope=negative_slope).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCEWithLogitsLoss()
    objective = getattr(args, 'objective', 'supervised')
    binary_weight = getattr(args, 'binary_weight', 0.01)
    generator = torch.Generator().manual_seed(args.seed)
    source = torch.utils.data.TensorDataset(
        torch.tensor(data['train']['X'][:, None], dtype=torch.float32),
        torch.tensor(data['train']['y'][:, None], dtype=torch.float32))
    loader = torch.utils.data.DataLoader(source, batch_size=args.batch_size,
                                         shuffle=True, generator=generator, num_workers=0)
    config = vars(args).copy()
    config.update(n=n, condition=condition, objective=objective, binary_weight=binary_weight, use_mask=use_mask,
                  activation=activation, negative_slope=negative_slope,
                  original_train_count=original_train_count,
                  maximum_target_density_exclusive=density_maximum, density_plan_sha256=density_plan_hash,
                  input_folder=str(folder.resolve()),
                  torch_version=str(torch.__version__), numpy_version=np.__version__,
                  python=platform.python_version(), platform=platform.platform(),
                  parameters=sum(p.numel() for p in model.parameters()),
                  sources={s: file_sha256(folder / f'{s}.npz') for s in data},
                  code_sha256={str(p.name): file_sha256(p) for p in (
                      Path(__file__), Path(__file__).parent / 'gol/cnn.py',
                      Path(__file__).parent / 'gol/core.py',
                      Path(__file__).parent / 'gol/differentiable_life.py',
                      Path(__file__).parent / 'cnn_monitor.py',
                      Path(__file__).parent / 'experiment_data.py')},
                  split_counts={s: len(d['X']) for s, d in data.items()})
    save_json(output / 'config.json', config)
    np.save(output / 'train_indices.npy', train_indices)
    history, best_key, stale, best_epoch = [], None, 0, 0
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        forward_total, binary_total = 0.0, 0.0
        last_progress = 0.0
        for batch_index, (X, y) in enumerate(loader, 1):
            optimizer.zero_grad(set_to_none=True)
            logits = model(X.to(args.device))
            if objective == 'rule':
                loss, forward_component, binary_component = rule_loss(
                    logits.sigmoid(), X.to(args.device), condition, binary_weight)
                forward_total += forward_component.item()*len(X)
                binary_total += binary_component.item()*len(X)
            else:
                loss = criterion(logits, y.to(args.device))
            if not torch.isfinite(loss):
                raise FloatingPointError('Nichtendlicher Trainingsverlust')
            loss.backward()
            optimizer.step()
            total += loss.item() * len(X)
            now = time.perf_counter()
            if now - last_progress >= 1 or batch_index == len(loader):
                write_progress(output, status='training', epoch=epoch, epochs=args.epochs,
                               batch=batch_index, batches=len(loader),
                               completed_examples=min(batch_index * args.batch_size, len(source)),
                               total_examples=len(source), n=n, condition=condition)
                last_progress = now
        write_progress(output, status='validation', epoch=epoch, epochs=args.epochs,
                       n=n, condition=condition)
        val = data['validation']
        p = probabilities(model, val['X'], args.batch_size, args.device)
        pred = (p >= 0.5).astype(np.uint8)
        metrics = score(pred, val, condition)
        # Drittes Kriterium folgt dem jeweiligen Loss. Rule nutzt keine y-Labels.
        if objective == 'rule':
            val_loss = 0.0
            with torch.inference_mode():
                for start in range(0, len(p), args.batch_size):
                    stop = start+args.batch_size
                    loss, _, _ = rule_loss(torch.as_tensor(p[start:stop, None], device=args.device),
                        torch.as_tensor(val['X'][start:stop, None], dtype=torch.float32,
                                        device=args.device), condition, binary_weight)
                    val_loss += loss.item()*len(p[start:stop])/len(p)
        else:
            q = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
            val_loss = float(-(val['y'] * np.log(q) + (1-val['y']) * np.log1p(-q)).mean())
        key = (metrics['validity'], -metrics['mean_wrong_target_cells'], -val_loss)
        record = dict(epoch=epoch, train_loss=total / len(source),
                      validation_loss=val_loss, objective=objective,
                      forward_train_loss=forward_total/len(source) if objective == 'rule' else None,
                      binary_train_loss=binary_total/len(source) if objective == 'rule' else None, **metrics)
        history.append(record)
        save_json(output / 'history.json', history)
        print(f'N{n}/{condition} Epoche {epoch}: loss={record["train_loss"]:.4f}, '
              f'val gueltig={metrics["validity"]:.4f}, '
              f'falsche Zielzellen={metrics["mean_wrong_target_cells"]:.2f}', flush=True)
        if best_key is None or key > best_key:
            best_key, stale = key, 0
            best_epoch = epoch
            temporary = output / 'best.tmp'
            torch.save({'state_dict': model.state_dict(), 'config': config,
                        'epoch': epoch, 'validation': metrics}, temporary)
            temporary.replace(output / 'best.pt')
        else:
            stale += 1
        record_epoch(output, val, p, history, n, condition, best_epoch)
        if stale >= args.patience:
            break
    save_json(output / 'training_summary.json', {
        'epochs_completed': len(history), 'training_seconds': time.perf_counter() - started,
        'best_validation_validity': best_key[0], 'test_evaluated': False})
    write_progress(output, status='complete', epoch=history[-1]['epoch'],
                   epochs=args.epochs, best_epoch=best_epoch, n=n, condition=condition)


def evaluate(args, folder, condition, n, output):
    report = output / 'test_summary.json'
    if report.exists():
        raise ValueError(f'Testauswertung existiert bereits: {report}')
    checkpoint_dir = getattr(args, 'checkpoint_dir', None)
    checkpoint_path = (Path(checkpoint_dir) / f'N{n}' / condition if checkpoint_dir else output) / 'best.pt'
    checkpoint = torch.load(checkpoint_path, map_location=args.device, weights_only=True)
    config = checkpoint['config']
    if config['n'] != n or config['condition'] != condition:
        raise ValueError('Checkpoint passt nicht zu Grid/Rand')
    for split, digest in config['sources'].items():
        if digest != file_sha256(folder / f'{split}.npz'):
            raise ValueError(f'Datensatz seit Training veraendert: {split}')
    payload = load_split(folder / 'test.npz', condition, n, 'test')
    model = ReverseCNN(condition, config['width'], config['depth'],
                       use_mask=config.get('use_mask', True),
                       activation=config.get('activation', 'relu'),
                       negative_slope=config.get('negative_slope', 0.01)).to(args.device)
    model.load_state_dict(checkpoint['state_dict'])
    # Ein Warm-up ausserhalb der Messung. Gemessen wird sequentielle Inferenz
    # pro Board inkl. Transfer, Schwelle und Pflichtpruefung, ohne Modellladen.
    probabilities(model, payload['X'][:1], 1, args.device)
    predictions, records = [], []
    for identifier, X in zip(payload['target_id'], payload['X']):
        started = time.perf_counter()
        pred = (probabilities(model, X[None], 1, args.device) >= 0.5).astype(np.uint8)
        wrong = int(errors(pred, X[None], condition)[0])
        seconds = time.perf_counter() - started
        predictions.append(pred[0])
        records.append({'target_id': str(identifier), 'n': n, 'condition': condition,
                        'target_density': float(X.mean()), 'valid': wrong == 0,
                        'wrong_target_cells': wrong, 'inference_and_check_seconds': seconds})
    pred = np.stack(predictions)
    bins = density_bins(payload['X'])
    grouped = []
    for b in range(10):
        select = bins == b
        grouped.append({'lower': b/10, 'upper': (b+1)/10,
                        'n': int(select.sum()),
                        'validity': float(np.mean([r['valid'] for r, keep in zip(records, select) if keep]))
                        if select.any() else None})
    summary = {'cnn': score(pred, payload, condition),
               'repeat_target_baseline': score(payload['X'], payload, condition),
               'zero_predecessor_baseline': score(np.zeros_like(pred), payload, condition),
               'density_groups': grouped, 'checkpoint_epoch': checkpoint['epoch'],
               'checkpoint_sha256': file_sha256(checkpoint_path),
               'evaluation_device': args.device, 'evaluation_threads': args.threads,
               'torch_version': str(torch.__version__),
               'median_inference_and_check_seconds': float(np.median([
                   r['inference_and_check_seconds'] for r in records]))}
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / 'test_predictions.npz', target_id=payload['target_id'],
                        X=payload['X'], predecessor=pred)
    with (output / 'test_records.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    save_json(report, summary)
    print(f'N{n}/{condition}: {summary["cnn"]}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['train', 'evaluate'])
    parser.add_argument('--input', nargs='+', default=['data_cnn_equal'])
    parser.add_argument('--sizes', nargs='+', type=int, default=[5, 10, 15, 20])
    parser.add_argument('--conditions', nargs='+', choices=list(CONDITIONS), default=list(CONDITIONS))
    parser.add_argument('--output-dir', default='auswertungen/cnn/results_cnn_seed42')
    parser.add_argument('--checkpoint-dir', help='Optionaler Modellordner für evaluate')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--width', type=int, default=32)
    parser.add_argument('--depth', type=int, default=12)
    parser.add_argument('--activation', choices=['relu', 'leaky_relu'], default='relu')
    parser.add_argument('--negative-slope', type=float, default=0.01)
    parser.add_argument('--no-mask', dest='use_mask', action='store_false',
                        help='Nur das Zielbrett als Eingabekanal verwenden')
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--live', action='store_true', help='Trainingsfenster pro Modell oeffnen')
    parser.add_argument('--objective', choices=['supervised', 'rule'], default='supervised')
    parser.add_argument('--binary-weight', type=float, default=0.01)
    parser.add_argument('--density-plan', help='JSON-Plan fuer tatsaechliche Zieldichte; nur Training filtern')
    parser.add_argument('--train-count', type=int, help='Optional gleiche Trainingsmenge pro Kombination')
    args = parser.parse_args()
    if not np.isfinite(args.negative_slope) or not 0 < args.negative_slope < 1:
        parser.error('--negative-slope muss endlich und zwischen 0 und 1 sein.')
    if args.checkpoint_dir and args.mode != 'evaluate':
        parser.error('--checkpoint-dir ist nur für evaluate verfügbar.')
    if min(args.epochs, args.patience, args.batch_size, args.width, args.depth, args.threads) < 1 or not 0 < args.lr < 1:
        parser.error('Mengen muessen positiv sein, Lernrate zwischen 0 und 1.')
    if not np.isfinite(args.binary_weight) or args.binary_weight < 0 or (args.train_count is not None and args.train_count < 1):
        parser.error('Binarisierungsgewicht muss endlich und >= 0 sein; Trainingsmenge positiv.')
    torch.set_num_threads(args.threads)
    found = discover(args.input, args.sizes, require_all=False)
    for n in args.sizes:
        for condition in args.conditions:
            if (n, condition) not in found:
                parser.error(f'Datensatz fehlt: N{n}/{condition}')
    for n in args.sizes:
        for condition in args.conditions:
            output = Path(args.output_dir) / f'N{n}' / condition
            (train if args.mode == 'train' else evaluate)(
                args, found[n, condition], condition, n, output)


if __name__ == '__main__':
    main()
