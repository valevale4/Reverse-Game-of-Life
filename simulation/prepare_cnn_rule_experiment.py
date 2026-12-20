"""Dichtegrenze aus deduplizierten SAT-Zielen und Trainingsfallzahlen ableiten."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from experiment_data import CONDITIONS, board_id, load_split, save_json, file_sha256
from gol.core import step_batch


def choose_bounds(groups, sizes, minimum_samples=50, minimum_reachable_fraction=.2):
    bounds = {}
    for condition in CONDITIONS:
        stop = 0
        for b in range(10):
            band = [g for g in groups if g['condition'] == condition and g['bin'] == b and g['n'] in sizes]
            if len(band) != len(sizes) or any(
                    g['classified_unique_targets'] < minimum_samples or
                    g['reachable_fraction'] < minimum_reachable_fraction or
                    g['unknown_unique_targets'] for g in band):
                break
            stop = b+1
        if stop == 0:
            raise ValueError(f'Keine ausreichend belegte zusammenhaengende Dichtezone fuer {condition}')
        bounds[condition] = stop/10
    return bounds


def prepare(inputs, data_root, output, sizes=(5, 10, 15, 20)):
    if output.exists():
        raise ValueError(f'Plan existiert bereits: {output}')
    unique, provenance = {}, []
    for source in inputs:
        digest = hashlib.sha256()
        paths = sorted((source/'sat').glob('*.json'))
        if not paths:
            raise ValueError(f'Keine SAT-Ergebnisse: {source}')
        for index, path in enumerate(paths):
            raw = path.read_bytes()
            digest.update(path.name.encode()+hashlib.sha256(raw).digest())
            record = json.loads(raw)
            n, condition = record['grid_size'], record['boundary']
            target = np.asarray(record['target_board'])
            if n not in sizes or condition not in CONDITIONS:
                continue
            if target.shape != (n, n) or not np.all((target == 0) | (target == 1)):
                raise ValueError(f'Ungueltiges Ziel: {path}')
            target = target.astype(np.uint8)
            if hashlib.sha256(target.tobytes()).hexdigest() != record['target_sha256']:
                raise ValueError(f'Zielhash falsch: {path}')
            status = record['status']
            if status == 'SAT':
                predecessors = np.asarray(record['predecessors'])
                if len(predecessors) < 1 or len(predecessors) != record['predecessor_count']:
                    raise ValueError(f'SAT ohne passende Vorgaenger: {path}')
                if not np.array_equal(step_batch(predecessors, CONDITIONS[condition]),
                                      np.broadcast_to(target, predecessors.shape)):
                    raise ValueError(f'Ungueltiger SAT-Vorgaenger: {path}')
            elif status == 'UNSAT':
                if not record['complete_enumeration'] or record['predecessor_count'] != 0:
                    raise ValueError(f'UNSAT ohne vollstaendigen Ausschluss: {path}')
            key = (n, condition, board_id(target))
            b = min(9, 10*int(target.sum())//(n*n))
            known = status if status in ('SAT', 'UNSAT') else 'UNKNOWN'
            if key in unique and unique[key][1] != known:
                old = unique[key][1]
                if old != 'UNKNOWN' and known != 'UNKNOWN':
                    raise ValueError(f'Widerspruechliche SAT-Ergebnisse: {path}')
                known = old if known == 'UNKNOWN' else known
            unique[key] = (b, known)
            if index % 3000 == 0:
                print(f'Dichteanalyse {source.name}: {index+1}/{len(paths)}', flush=True)
        provenance.append({'folder': str(source.resolve()), 'files': len(paths),
                           'result_set_sha256': digest.hexdigest()})
    groups = []
    for n in sizes:
        for condition in CONDITIONS:
            for b in range(10):
                states = [state for (size, cond, _), (band, state) in unique.items()
                          if size == n and cond == condition and band == b]
                sat, unsat = states.count('SAT'), states.count('UNSAT')
                groups.append({'n': n, 'condition': condition, 'bin': b,
                               'classified_unique_targets': sat+unsat,
                               'unknown_unique_targets': states.count('UNKNOWN'),
                               'SAT': sat, 'UNSAT': unsat,
                               'reachable_fraction': sat/(sat+unsat) if sat+unsat else 0})
    bounds = choose_bounds(groups, sizes)
    counts = []
    for n in sizes:
        for condition in CONDITIONS:
            path = data_root/f'N{n}'/condition/'train.npz'
            data = load_split(path, condition, n, 'train')
            counts.append({'n': n, 'condition': condition, 'original_train_count': len(data['X']),
                           'eligible_train_count': int((data['X'].mean(axis=(1, 2)) < bounds[condition]).sum()),
                           'train_sha256': file_sha256(path)})
    matched = min(row['eligible_train_count'] for row in counts)
    if matched < 1:
        raise ValueError('Keine gemeinsame Trainingsmenge nach Filterung')
    plan = {'schema': 'cnn_rule_density_plan_v1', 'exploratory': True,
            'selection_rule': {'bins': 'actual target density [b/10,(b+1)/10)',
                'minimum_classified_unique_targets_per_bin_per_size': 50,
                'minimum_reachable_fraction_per_bin_per_size': .2,
                'same_range_across_sizes': True, 'contiguous_from_zero': True,
                'unknown_blocks_selection': True},
            'maximum_target_density_exclusive': bounds, 'matched_train_count': matched,
            'sources': provenance, 'groups': groups, 'training_counts': counts,
            'limitations': ['20% und 50 Faelle sind explorative Projektentscheidungen, keine Naturkonstanten.',
                           'SAT-Verteilung zufaelliger Ziele unterscheidet sich von Forward-generierten CNN-Zielen.',
                           'Validations- und Testdaten beeinflussen diese Grenzwahl nicht.']}
    output.parent.mkdir(parents=True, exist_ok=True)
    save_json(output, plan)
    print(f'Dichtegrenzen (exklusiv): {bounds}; gemeinsame Trainingsmenge: {matched}', flush=True)
    return plan


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', nargs='+', type=Path,
                        default=[Path(f'auswertungen/sat/results_sat_N{n}') for n in (5, 10, 15, 20)])
    parser.add_argument('--data', type=Path, default=Path('data_cnn_equal'))
    parser.add_argument('--output', type=Path, default=Path('auswertungen/cnn/cnn_rule_experiment/density_plan.json'))
    args = parser.parse_args()
    prepare(args.input, args.data, args.output)
