"""Gleich viele Trainingsboards pro Groesse UND Rand aus vorhandenen NPZ-Dateien waehlen."""
from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import tempfile
import numpy as np
from experiment_data import discover, load_split, stratified_indices, describe, save_json, file_sha256


def select_training_data(inputs, output='data_cnn_equal', count=None, seed=42,
                         sizes=(5, 10, 15, 20), require_all=True):
    if seed < 0:
        raise ValueError('Seed muss nichtnegativ sein.')
    combinations = discover(inputs, sizes, require_all)
    output = Path(output).resolve()
    if output.exists():
        raise ValueError(f'Ausgabeordner existiert bereits: {output}')
    records, minimum = [], None
    # Erst alle acht Trainingsdateien validieren; nur einen Datensatz gleichzeitig halten.
    for (n, condition), folder in combinations.items():
        data = load_split(folder / 'train.npz', condition, n, 'train')
        size = len(data['X'])
        minimum = size if minimum is None else min(minimum, size)
        records.append((n, condition, folder, size))
    chosen = minimum if count is None else count
    if chosen is None or chosen < 1 or chosen > minimum:
        raise ValueError(f'--count muss zwischen 1 und {minimum} liegen.')
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output.name + '_partial_', dir=output.parent))
    report = {'schema_version': 1, 'seed': seed, 'selected_train_count': chosen,
              'minimum_available_train_count': minimum,
              'selection': 'proportional target-density strata; no replacement',
              'target_density_bin_edges': np.linspace(0, 1, 11).tolist(), 'datasets': []}
    global_membership = {}
    try:
        for n, condition, folder, size in records:
            destination = staging / f'N{n}' / condition
            destination.mkdir(parents=True)
            entry = {'n': n, 'condition': condition, 'source': str(folder),
                     'available_train_count': size, 'splits': {}}
            local_seen = set()
            for split in ('train', 'validation', 'test'):
                source = folder / f'{split}.npz'
                data = load_split(source, condition, n, split)
                if len(data['X']) == 0:
                    raise ValueError(f'Leerer {split}-Split: {source}')
                ids = set(data['target_id'])
                if local_seen & ids:
                    raise ValueError(f'Ziel-Leakage zwischen Splits: {folder}')
                local_seen.update(ids)
                for identifier in ids:
                    previous = global_membership.setdefault(identifier, split)
                    if previous != split:
                        raise ValueError(f'Ziel-Leakage auch zwischen Randbedingungen: N={n}.')
                if split == 'train':
                    # Groesse/Rand eigener reproduzierbarer Strom.
                    derived = np.random.SeedSequence([seed, n, int(condition == 'fixed_live')])
                    indices = stratified_indices(data['X'], chosen, derived)
                    selected = {}
                    for key, value in data.items():
                        # Alle beispielbezogenen Metadaten mit denselben Indizes mitnehmen.
                        selected[key] = value[indices] if value.ndim > 0 and len(value) == size else value
                    selected['selection_source_index'] = indices
                    selected['selection_seed'] = np.asarray(seed)
                    np.savez_compressed(destination / 'train.npz', **selected)
                    np.save(destination / 'train_indices.npy', indices, allow_pickle=False)
                    entry['splits'][split] = {'before': describe(data), 'after': describe(selected)}
                else:
                    # Bytegenau dieselben gehaltenen Validation-/Testdateien behalten.
                    shutil.copyfile(source, destination / f'{split}.npz')
                    entry['splits'][split] = describe(data)
                entry['splits'][split]['source_sha256'] = file_sha256(source)
            report['datasets'].append(entry)
            print(f'N={n} {condition}: train {size} -> {chosen}; Validation/Test kopiert.', flush=True)
        save_json(staging / 'selection_summary.json', report)
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', nargs='+', default=['data_reverse_unique_N5', 'data_reverse_unique_N10',
                                                   'data_reverse_unique_N15', 'data_reverse_unique_N20'])
    parser.add_argument('--output-dir', default='data_cnn_equal')
    parser.add_argument('--count', type=int, help='Standard: kleinster Trainingssplit aller acht Kombinationen')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--sizes', nargs='+', type=int, default=[5, 10, 15, 20])
    args = parser.parse_args()
    try:
        report = select_training_data(args.input, args.output_dir, args.count, args.seed, args.sizes)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Fertig: {report['selected_train_count']} Trainingsboards je Modell in {args.output_dir}")


if __name__ == '__main__':
    main()
