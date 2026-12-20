"""Vollständige Leaky-Ablation zur bestehenden Hauptserie (Seed 42).

Startet acht Trainings, Validation-Vergleich, acht Tests und Gesamtvergleich.
--check-only prüft sämtliche Referenzen ohne Training oder Änderungen.
Abgeschlossene Läufe werden geprüft und übersprungen; kein Epochentraining-Resume.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from experiment_data import CONDITIONS, file_sha256

ROOT = Path(__file__).resolve().parent
CNN = ROOT / 'auswertungen/cnn'
BASE = CNN / 'results_cnn_rule_comparison_seed42/rule_all'
RUN = CNN / 'results_cnn_leaky_seed42'
TESTS = CNN / 'testvergleich_leaky_seed42'
DATA = ROOT / 'data_cnn_equal'
GROUPS = [(n, c) for n in (5, 10, 15, 20) for c in CONDITIONS]
SETTINGS = dict(seed=42, epochs=100, patience=15, batch_size=128, width=32,
                depth=12, lr=.001, device='cpu', threads=4, objective='rule',
                binary_weight=.01, train_count=None, density_plan_sha256=None)


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_config(cfg, n, condition, activation, reference=None):
    for key, value in {**SETTINGS, 'n': n, 'condition': condition}.items():
        if cfg.get(key) != value:
            raise ValueError(f'N{n}/{condition}: Einstellung {key} weicht ab')
    if not cfg.get('use_mask', True) or cfg.get('activation', 'relu') != activation:
        raise ValueError(f'N{n}/{condition}: Maske oder Aktivierung weicht ab')
    if activation == 'leaky_relu' and cfg.get('negative_slope') != .01:
        raise ValueError('Leaky-Steigung muss 0,01 sein')
    if cfg['split_counts']['train'] != 8099:
        raise ValueError('Erwartet werden 8’099 Trainingspaare')
    if cfg['torch_version'] != str(torch.__version__) or cfg['numpy_version'] != np.__version__:
        raise ValueError('PyTorch-/NumPy-Version unterscheidet sich von der Referenz')
    for split in ('train', 'validation', 'test'):
        if cfg['sources'][split] != file_sha256(DATA/f'N{n}'/condition/f'{split}.npz'):
            raise ValueError(f'N{n}/{condition}: {split}-Daten verändert')
    if reference and cfg['sources'] != reference['sources']:
        raise ValueError('Abweichende Datenbestände')


def preflight():
    refs = {}
    for n, c in GROUPS:
        suffix = Path(f'N{n}')/c
        cfg = read(BASE/suffix/'config.json')
        check_config(cfg, n, c, 'relu')
        for name in ('core.py', 'differentiable_life.py'):
            if cfg['code_sha256'][name] != file_sha256(ROOT/'gol'/name):
                raise ValueError(f'Life-Regel seit Referenztraining verändert: {name}')
        refs[n, c] = cfg
        # Stop before any expensive work if the previous comparison is incomplete.
        for model in ('bce_12', 'life_12', 'life_6', 'life_12_ohne_maske'):
            for name in ('test_summary.json', 'test_predictions.npz', 'test_records.csv'):
                if not (CNN/'testvergleich_seed42'/model/suffix/name).is_file():
                    raise ValueError(f'Vorhandener Test fehlt: {model}/{suffix}/{name}')
        if not (BASE/suffix/'best.pt').is_file():
            raise ValueError(f'Referenzmodell fehlt: {suffix}')
        folder = RUN/suffix
        if folder.exists():
            if not (folder/'training_summary.json').is_file():
                raise ValueError(f'Unvollständiges Training: {folder}. Vor einem Neustart separat sichern/umbenennen.')
            check_config(read(folder/'config.json'), n, c, 'leaky_relu', cfg)
            if not np.array_equal(np.load(folder/'train_indices.npy'), np.load(BASE/suffix/'train_indices.npy')):
                raise ValueError(f'Andere Trainingsauswahl: {folder}')
        result = TESTS/'life_12_leaky'/suffix/'test_summary.json'
        if result.exists():
            summary = read(result)
            if summary['checkpoint_sha256'] != file_sha256(folder/'best.pt'):
                raise ValueError(f'Test gehört zu anderem Modell: {result}')
            if (summary['evaluation_device'], summary['evaluation_threads']) != ('cpu', 4):
                raise ValueError(f'Andere Testumgebung: {result}')
    return refs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--live', action='store_true', help='Trainingsfenster wie bei den bisherigen Läufen öffnen')
    args = parser.parse_args()
    refs = preflight()
    print('Vorprüfung bestanden: 8 Gruppen, identische Daten und Referenzeinstellungen.', flush=True)
    if args.check_only:
        return

    def run(script, *options):
        subprocess.run([sys.executable, str(ROOT/script), *map(str, options)], cwd=ROOT, check=True)

    for n, c in GROUPS:
        suffix = Path(f'N{n}')/c
        folder = RUN/suffix
        if not (folder/'training_summary.json').exists():
            print(f'Training Leaky ReLU: N{n}/{c}', flush=True)
            options = ['train', '--input', DATA, '--output-dir', RUN, '--sizes', n, '--conditions', c,
                       '--activation', 'leaky_relu', '--negative-slope', '.01',
                       '--objective', 'rule', '--binary-weight', '.01', '--depth', 12,
                       '--width', 32, '--seed', 42, '--epochs', 100, '--patience', 15,
                       '--batch-size', 128, '--lr', '.001', '--device', 'cpu', '--threads', 4]
            if args.live:
                options.append('--live')
            run('run_cnn.py', *options)
        check_config(read(folder/'config.json'), n, c, 'leaky_relu', refs[n, c])
        if not np.array_equal(np.load(folder/'train_indices.npy'), np.load(BASE/suffix/'train_indices.npy')):
            raise ValueError(f'Andere Trainingsauswahl: {folder}')
    run('analyze_cnn_depth.py', '--leaky', RUN)
    # Evaluate the historical frozen test split only after selecting all checkpoints.
    for n, c in GROUPS:
        if (TESTS/'life_12_leaky'/f'N{n}'/c/'test_summary.json').exists():
            print(f'Vorhandener geprüfter Test bleibt erhalten: N{n}/{c}', flush=True)
            continue
        run('run_cnn.py', 'evaluate', '--input', DATA, '--checkpoint-dir', RUN,
            '--output-dir', TESTS/'life_12_leaky', '--sizes', n, '--conditions', c,
            '--device', 'cpu', '--threads', 4)
    run('analyze_cnn_test_comparison.py', '--leaky', RUN, '--leaky-tests', TESTS)
    print(f'Fertig: {TESTS / "bericht.html"}', flush=True)


if __name__ == '__main__':
    main()
