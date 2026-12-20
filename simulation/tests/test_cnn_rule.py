import argparse
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from gol.core import step_batch
from gol.differentiable_life import soft_life, rule_loss
from experiment_data import CONDITIONS
from run_cnn import train, training_selection
from prepare_cnn_rule_experiment import choose_bounds


class DifferentiableLifeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_all_512_binary_3x3_inputs_and_both_boundaries(self):
        boards = ((np.arange(512)[:, None] >> np.arange(9)) & 1).reshape(-1, 3, 3).astype(np.uint8)
        for condition, boundary in CONDITIONS.items():
            actual = soft_life(torch.tensor(boards[:, None], dtype=torch.float64), condition)
            np.testing.assert_array_equal(actual[:, 0].numpy(), step_batch(boards, boundary))

    def test_project_sizes_and_batch_separation(self):
        rng = np.random.default_rng(42)
        for n in (5, 10, 15, 20):
            boards = (rng.random((8, n, n)) < .4).astype(np.uint8)
            for condition, boundary in CONDITIONS.items():
                p = torch.tensor(boards[:, None], dtype=torch.float64)
                actual = soft_life(p, condition)
                np.testing.assert_array_equal(actual[:, 0], step_batch(boards, boundary))
                torch.testing.assert_close(actual[:1], soft_life(p[:1], condition))

    def test_gradients_with_finite_differences(self):
        for condition in CONDITIONS:
            p = (.15 + .7*torch.rand(1, 1, 3, 3, dtype=torch.float64)).requires_grad_()
            self.assertTrue(torch.autograd.gradcheck(lambda x: soft_life(x, condition), (p,),
                                                    eps=1e-6, atol=1e-5))

    def test_alternative_valid_predecessors_receive_same_loss(self):
        target = torch.zeros(1, 1, 5, 5)
        alternative = target.clone()
        alternative[0, 0, 2, 2] = 1
        a, _, _ = rule_loss(target, target, 'torus')
        b, _, _ = rule_loss(alternative, target, 'torus')
        torch.testing.assert_close(a, b)
        self.assertLess(a.item(), 2e-6)
        p = torch.full_like(target, .3, requires_grad=True)
        loss, _, _ = rule_loss(p, target, 'fixed_live')
        loss.backward()
        self.assertTrue(torch.isfinite(p.grad).all())

    def test_density_filter_uses_target_and_leaves_validation_unchanged(self):
        X = np.zeros((3, 5, 5), dtype=np.uint8)
        X[1].flat[:5] = 1  # exakt .2: obere exklusive Grenze
        X[2].flat[:2] = 1
        payload = {'X': X, 'y': 1-X, 'target_id': np.array(['a', 'b', 'c'])}
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as tmp:
            import json
            path = Path(tmp)/'plan.json'
            path.write_text(json.dumps({'maximum_target_density_exclusive': {'torus': .2}}))
            data = {'train': payload.copy(), 'validation': payload.copy()}
            args = argparse.Namespace(density_plan=str(path), train_count=None, seed=42)
            indices, maximum, digest = training_selection(data, args, 'torus')
            np.testing.assert_array_equal(indices, [0, 2])
            self.assertEqual(len(data['validation']['X']), 3)
            self.assertEqual(len(data['train']['X']), 2)
            self.assertEqual(maximum, .2)
            self.assertTrue(digest)

    def test_unknown_or_insufficient_density_bins_block_selection(self):
        groups = [dict(condition=c, n=n, bin=b, classified_unique_targets=100,
                       reachable_fraction=.9 if b < 3 else .1, unknown_unique_targets=0)
                  for c in CONDITIONS for n in (5, 10) for b in range(10)]
        self.assertEqual(choose_bounds(groups, (5, 10)), {'torus': .3, 'fixed_live': .3})
        groups[1]['unknown_unique_targets'] = 1
        self.assertEqual(choose_bounds(groups, (5, 10))['torus'], .1)

    def test_rule_training_does_not_learn_stored_predecessor(self):
        # Dasselbe Ziel und zwei gueltige Labels: Gewichte muessen identisch bleiben.
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(12)
            y = (rng.random((200, 5, 5)) < .3).astype(np.uint8)
            y[0] = 0
            X = step_batch(y, CONDITIONS['torus'])
            _, indices = np.unique(X.reshape(200, -1), axis=0, return_index=True)
            self.assertEqual(indices[0], 0)
            for split, rows in zip(('train', 'validation', 'test'),
                                    (indices[:8], indices[8:12], indices[12:16])):
                np.savez(root/f'{split}.npz', X=X[rows], y=y[rows],
                         boundary='wrap', task='reverse', split=split)
            args = argparse.Namespace(seed=42, width=4, depth=2, device='cpu',
                lr=.001, batch_size=4, epochs=2, patience=2, objective='rule', binary_weight=.01)
            train(args, root, 'torus', 5, root/'a')
            rows = indices[:8]
            y[0, 2, 2] = 1
            np.savez(root/'train.npz', X=X[rows], y=y[rows], boundary='wrap', task='reverse', split='train')
            train(args, root, 'torus', 5, root/'b')
            a = torch.load(root/'a/best.pt', weights_only=True)
            b = torch.load(root/'b/best.pt', weights_only=True)
            self.assertEqual(a['epoch'], b['epoch'])
            for key in a['state_dict']:
                torch.testing.assert_close(a['state_dict'][key], b['state_dict'][key], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
