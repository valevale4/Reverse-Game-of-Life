import unittest
import torch
from gol.cnn import ReverseCNN


class ActivationTests(unittest.TestCase):
    def test_negative_signal_and_gradient_survive_only_with_leaky(self):
        for activation, expected in [('relu', 0.0), ('leaky_relu', -0.02)]:
            model = ReverseCNN('torus', width=1, depth=1, use_mask=False,
                               activation=activation, negative_slope=0.01)
            with torch.no_grad():
                model.layers[0].weight.zero_()
                model.layers[0].weight[0, 0, 1, 1] = 1
                model.layers[0].bias.zero_()
                model.head.weight.fill_(1)
                model.head.bias.zero_()
            x = torch.full((1, 1, 5, 5), -2.0, requires_grad=True)
            y = model(x)
            torch.testing.assert_close(y, torch.full_like(y, expected))
            y.sum().backward()
            torch.testing.assert_close(x.grad, torch.full_like(x, 0 if activation == 'relu' else 0.01))

    def test_same_initial_weights_and_legacy_checkpoint(self):
        torch.manual_seed(42)
        relu = ReverseCNN('fixed_live', width=4, depth=2)
        torch.manual_seed(42)
        leaky = ReverseCNN('fixed_live', width=4, depth=2, activation='leaky_relu')
        self.assertEqual(relu.state_dict().keys(), leaky.state_dict().keys())
        for key in relu.state_dict():
            torch.testing.assert_close(relu.state_dict()[key], leaky.state_dict()[key])
        legacy = ReverseCNN('fixed_live', width=4, depth=2)
        legacy.load_state_dict(relu.state_dict())
        x = torch.rand(2, 1, 5, 5)
        torch.testing.assert_close(legacy(x), relu(x))

    def test_invalid_settings(self):
        for slope in [0, 1, float('nan'), float('inf')]:
            with self.assertRaises(ValueError):
                ReverseCNN('torus', negative_slope=slope)
        with self.assertRaises(ValueError):
            ReverseCNN('torus', activation='unknown')


if __name__ == '__main__':
    unittest.main()
