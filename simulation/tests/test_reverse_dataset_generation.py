"""Aus Projektroot: python -m unittest discover -s tests -p test_reverse_dataset_generation.py"""
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
from gol.core import Boundary, step
from gol.dataset import Dataset
from generate_reverse_dataset import generate, write_dataset, target_id, generate_until_unique


class GenerationTests(unittest.TestCase):
    def test_forward_and_reproducibility_all_sizes(self):
        for n in (3, 5, 10, 15, 20):
            for boundary in (Boundary.WRAP, Boundary.FIXED_ONES):
                first = generate(n, 8, [0.1, 0.5, 0.9], 12, boundary)
                second = generate(n, 8, [0.1, 0.5, 0.9], 12, boundary)
                for a, b in zip(first, second):
                    np.testing.assert_array_equal(a, b)
                for X, y in zip(first[0], first[1]):
                    np.testing.assert_array_equal(step(y, boundary), X)
                if boundary == Boundary.FIXED_ONES:
                    self.assertTrue(np.all(first[0][:, [0, 0, -1, -1], [0, -1, 0, -1]] == 0))

    def test_saved_splits_compatibility_and_no_leakage(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp) / 'data'
            report = write_dataset(output, 5, 120, [0.1, 0.5, 0.9])
            seen = {}
            for name in ('torus', 'fixed_live'):
                total = 0
                boundary_ids = set()
                for split in ('train', 'validation', 'test'):
                    path = output / name / (split + '.npz')
                    dataset = Dataset.load(path)
                    with np.load(path, allow_pickle=False) as data:
                        total += len(data['X'])
                        self.assertGreater(len(dataset), 0)
                        for identifier, x, y in zip(data['target_id'], data['X'], data['y']):
                            self.assertNotIn(str(identifier), boundary_ids)
                            boundary_ids.add(str(identifier))
                            self.assertEqual(seen.setdefault(str(identifier), split), split)
                            self.assertEqual(identifier, target_id(x))
                            np.testing.assert_array_equal(step(y, dataset.boundary), x)
                self.assertEqual(total, report["conditions"][name]["total"]["unique_targets"])
                self.assertEqual(total + report["conditions"][name]["duplicates_removed"], 360)
                self.assertLess(total, 360)
            with self.assertRaises(FileExistsError):
                write_dataset(output, 5)
            self.assertEqual(report['forward_steps'], 1)

    def test_extreme_duplicates_never_leak(self):
        with tempfile.TemporaryDirectory() as temp:
            report = write_dataset(Path(temp) / 'data', 5, 10, [1.0])
            for condition in report['conditions'].values():
                self.assertEqual(condition['total']['unique_targets'], 1)
                self.assertEqual(sorted(v['samples'] for v in condition['splits'].values()), [0, 0, 1])
            self.assertTrue(report['warnings'])

    def test_paired_boundaries_and_density_order(self):
        torus = generate(5, 3, [.1, .9], 42, Boundary.WRAP)
        fixed = generate(5, 3, [.1, .9], 42, Boundary.FIXED_ONES)
        reversed_density = generate(5, 3, [.9, .1], 42, Boundary.WRAP)
        np.testing.assert_array_equal(torus[1], fixed[1])
        np.testing.assert_array_equal(torus[1][:3], reversed_density[1][3:])

    def test_reproducible_stratified_splits(self):
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp) / 'a', Path(temp) / 'b'
            ra = write_dataset(a, 5, 250)
            rb = write_dataset(b, 5, 250)
            self.assertEqual(ra, rb)
            for boundary in ('torus', 'fixed_live'):
                info = ra['conditions'][boundary]
                hist = np.array(info['total']['target_density_histogram'])
                for name, fraction in zip(('train', 'validation', 'test'), (.8,.1,.1)):
                    # At most two membership strata per boundary and density bin.
                    observed = np.array(info['splits'][name]['target_density_histogram'])
                    self.assertTrue(np.all(np.abs(observed - fraction * hist) <= 2))
                    with np.load(a / boundary / (name + '.npz')) as x, np.load(b / boundary / (name + '.npz')) as y:
                        for key in x.files:
                            np.testing.assert_array_equal(x[key], y[key])

    def test_target_count_exact_and_reproducible(self):
        for boundary in (Boundary.WRAP, Boundary.FIXED_ONES):
            args = (5, 150, [.2, .3, .4], 42, boundary, 20)
            a, stats = generate_until_unique(*args)
            b, other = generate_until_unique(*args)
            self.assertEqual(stats['stop_reason'], 'target_reached')
            self.assertEqual(len(a[0]), 150)
            self.assertEqual(stats['retained_per_source_probability'], {'0.2':50, '0.3':50, '0.4':50})
            self.assertEqual(len({x.tobytes() for x in a[0]}), 150)
            self.assertEqual(stats['samples'], 150 + stats['duplicate_candidates'])
            for x, y in zip(a, b):
                np.testing.assert_array_equal(x, y)
            for x, y in zip(a[0], a[1]):
                np.testing.assert_array_equal(step(y, boundary), x)

    def test_timeout_saves_partial_results(self):
        with tempfile.TemporaryDirectory() as temp:
            result = write_dataset(Path(temp)/'limited', 5, densities=[1.0],
                                   target_count=10, time_limit=.1)
            for name, info in result['conditions'].items():
                self.assertEqual(info['generated']['stop_reason'], 'time_limit')
                self.assertFalse(info['generated']['target_reached'])
                self.assertEqual(info['total']['samples'], 1)
                loaded = Dataset.load(Path(temp)/'limited'/name/'train.npz')
                self.assertEqual(len(loaded), 1)

    def test_immediate_timeout_saves_empty(self):
        with tempfile.TemporaryDirectory() as temp:
            with patch('generate_reverse_dataset.time.monotonic', side_effect=range(100)):
                report = write_dataset(Path(temp)/'empty', 5, condition='torus',
                                       target_count=10, time_limit=.01)
            self.assertEqual(report['conditions']['torus']['total']['samples'], 0)

    def test_per_density_quotas_not_transferable(self):
        # Dichte 1.0 kann nur ein Ziel liefern: Dichte .3 darf ihre Quote
        # nicht ueberfuellen, um die Gesamtzahl trotzdem zu erreichen.
        data, stats = generate_until_unique(5, 20, [.3, 1.0], 42, Boundary.WRAP, .1)
        self.assertEqual(stats['stop_reason'], 'time_limit')
        self.assertEqual(stats['retained_per_source_probability'], {'0.3':10, '1.0':1})
        self.assertEqual(stats['missing_per_source_probability'], {'0.3':0, '1.0':9})
        self.assertEqual(len(data[0]), 11)
        self.assertEqual(len({x.tobytes() for x in data[0]}), 11)

    def test_invalid_arguments(self):
        with tempfile.TemporaryDirectory() as temp:
            for kwargs in ({'count':0}, {'densities':[float('nan')]}, {'fractions':(.8,.2,.2)}, {'seed':-1}, {'target_count':0}, {'time_limit':float('nan')}):
                with self.assertRaises(ValueError):
                    write_dataset(Path(temp) / 'invalid', 5, **kwargs)


if __name__ == '__main__':
    unittest.main()
