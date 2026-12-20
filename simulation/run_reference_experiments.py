"""Reproduziert die beigefuegten Beispiele; Laufzeiten variieren je Rechner."""
import json
from pathlib import Path
import numpy as np
from gol.brute_force import run_experiment


def main():
    results = []
    output = Path(__file__).resolve().parent / 'auswertungen/bruteforce/results'
    for n in (3, 4):
        for zero in (False, True):
            results.extend(run_experiment(n=n, seed=42, force_zero_corners=zero,
                                          output_dir=output))
    targets = [('empty3', np.zeros((3,3), np.uint8)),
               ('full3', np.ones((3,3), np.uint8)),
               ('four3', np.array([[0,1,0],[1,0,1],[0,1,0]], np.uint8)),
               ('empty4', np.zeros((4,4), np.uint8))]
    for name, target in targets:
        results.extend(run_experiment(n=len(target), manual_target=target,
                                      target_name=name, output_dir=output))
    results.extend(run_experiment(n=5, seed=42, force_zero_corners=True,
                                  max_runtime_seconds=3.0, output_dir=output))
    # Konsolenausgabe; keine dritte Ergebnisdatei pro Versuch.
    for r in results:
        print(json.dumps({k:r[k] for k in ('grid_size','target_name','force_zero_corners',
              'boundary','complete_enumeration','checked_candidates','predecessor_count',
              'time_to_first_predecessor_seconds','total_runtime_seconds',
              'candidates_per_second','estimated_full_runtime_seconds')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
