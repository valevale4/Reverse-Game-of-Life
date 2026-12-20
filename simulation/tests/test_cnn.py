"""Integration: Randregeln, Training und wissenschaftliche Bewertungslogik."""
import argparse
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from gol.core import Boundary, step_batch
from gol.cnn import ReverseCNN, probabilities
from run_cnn import score, checked_splits, train, evaluate


class CNNTests(unittest.TestCase):
    def test_alternative_predecessor_counts_as_success(self):
        target = np.zeros((1, 5, 5), dtype=np.uint8)
        stored = target.copy()
        stored[0, 2, 2] = 1  # stirbt ebenfalls vollstaendig
        result = score(target, {'X': target, 'y': stored}, 'torus')
        self.assertEqual(result['validity'], 1)
        self.assertLess(result['predecessor_label_cell_accuracy'], 1)

    def test_fixed_live_is_not_dead_exterior(self):
        target = np.zeros((1, 5, 5), dtype=np.uint8)
        self.assertEqual(score(target, {'X': target, 'y': target}, 'torus')['validity'], 1)
        self.assertEqual(score(target, {'X': target, 'y': target}, 'fixed_live')['validity'], 0)

    def test_torus_translation_equivariance_and_gradient(self):
        torch.manual_seed(42)
        model = ReverseCNN('torus', width=4, depth=3)
        X = torch.rand(2, 1, 5, 5)
        shifted = torch.roll(X, (1, 2), (2, 3))
        torch.testing.assert_close(model(shifted), torch.roll(model(X), (1, 2), (2, 3)))
        model(X).sum().backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                            for p in model.parameters()))

    def test_training_checkpoint_and_separate_test_for_both_boundaries(self):
        torch.set_num_threads(1)
        for condition, boundary in [('torus', Boundary.WRAP), ('fixed_live', Boundary.FIXED_ONES)]:
            with self.subTest(condition=condition), tempfile.TemporaryDirectory(
                    dir=Path(__file__).resolve().parents[1]) as temp:
                root = Path(temp)
                rng = np.random.default_rng(12)
                y = (rng.random((200, 5, 5)) < 0.3).astype(np.uint8)
                X = step_batch(y, boundary)
                _, unique = np.unique(X.reshape(200, -1), axis=0, return_index=True)
                for split, indices in zip(('train', 'validation', 'test'),
                                           (unique[:8], unique[8:12], unique[12:16])):
                    np.savez(root / f'{split}.npz', X=X[indices], y=y[indices],
                             task='reverse', boundary=boundary.value, split=split)
                args = argparse.Namespace(seed=42, width=4, depth=2, device='cpu',
                    lr=0.001, batch_size=4, epochs=2, patience=2, threads=1)
                output = root / 'run'
                train(args, root, condition, 5, output)
                self.assertTrue((output / 'best.pt').exists())
                from view_cnn_training import read_frame, render_frame
                from matplotlib.backends.backend_agg import FigureCanvasAgg
                frame = read_frame(output / 'visuals/epoch_0002.json')
                previous = read_frame(output / 'visuals/epoch_0001.json')
                self.assertEqual([e['target_id'] for e in frame['examples']],
                                 [e['target_id'] for e in previous['examples']])
                self.assertEqual(len(frame['history']), 2)
                self.assertTrue(set(e['target_id'] for e in frame['examples']).issubset(
                    set(checked_splits(root, condition, 5)['validation']['target_id'])))
                fig = render_frame(frame, 1)
                FigureCanvasAgg(fig).draw()
                self.assertEqual(len(fig.axes), 9)
                self.assertFalse((output / 'test_summary.json').exists())
                evaluate(args, root, condition, 5, output)
                self.assertTrue((output / 'test_records.csv').exists())
                checkpoint = torch.load(output / 'best.pt', weights_only=True)
                model = ReverseCNN(condition, 4, 2)
                model.load_state_dict(checkpoint['state_dict'])
                with np.load(output / 'test_predictions.npz') as archive:
                    expected = probabilities(model, archive['X']) >= 0.5
                    np.testing.assert_array_equal(expected, archive['predecessor'])
                with self.assertRaises(ValueError):
                    evaluate(args, root, condition, 5, output)
                # Absichtliche Datenleckage wird vor dem Training erkannt.
                with np.load(root / 'train.npz') as source:
                    np.savez(root / 'test.npz', X=source['X'], y=source['y'],
                             task='reverse', boundary=boundary.value, split='test')
                with self.assertRaises(ValueError):
                    checked_splits(root, condition, 5)


if __name__ == '__main__':
    unittest.main()
