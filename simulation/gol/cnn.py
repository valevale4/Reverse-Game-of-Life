"""CNN fuer einen Reverse-Schritt; die Referenz-Engine bleibt unveraendert."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class ReverseCNN(nn.Module):
    """12 lokale Schichten: rezeptives Feld 25x25, keine Verkleinerung.

    Fixed-Live: Maske kennzeichnet das dynamische Grid. Verborgene Merkmale
    werden mit 0 aufgefuellt, denn sie sind keine lebendigen Life-Zellen.
    Die echte Fixed-Live-Regel gilt ausschliesslich in der Forward-Pruefung.
    """

    def __init__(self, condition: str, width: int = 32, depth: int = 12, *, use_mask: bool = True,
                 activation: str = 'relu', negative_slope: float = 0.01):
        super().__init__()
        if condition not in ('torus', 'fixed_live') or width < 1 or depth < 1:
            raise ValueError('Ungueltige CNN-Konfiguration')
        if activation not in ('relu', 'leaky_relu'):
            raise ValueError('Unbekannte Aktivierungsfunktion')
        if not math.isfinite(negative_slope) or not 0 < negative_slope < 1:
            raise ValueError('negative_slope muss endlich und zwischen 0 und 1 sein')
        self.condition = condition
        self.use_mask = use_mask
        self.activation = activation
        self.negative_slope = negative_slope
        self.layers = nn.ModuleList([
            nn.Conv2d(2 if i == 0 else width, width, 3) for i in range(depth)
        ])
        self.head = nn.Conv2d(width, 1, 1)
        if not use_mask:
            # For the ablation, keep the same initial target weights, biases and
            # subsequent layers as the masked model with the same seed.
            first = self.layers[0]
            with torch.random.fork_rng(devices=[]), torch.no_grad():
                single_channel = nn.Conv2d(1, width, 3)
                single_channel.weight.copy_(first.weight[:, :1])
                single_channel.bias.copy_(first.bias)
            self.layers[0] = single_channel

    def forward(self, target):
        x = torch.cat((target, torch.ones_like(target)), dim=1) if self.use_mask else target
        for layer in self.layers:
            x = F.pad(x, (1, 1, 1, 1), mode=(
                'circular' if self.condition == 'torus' else 'constant'))
            x = layer(x)
            x = (F.relu(x) if self.activation == 'relu'
                 else F.leaky_relu(x, negative_slope=self.negative_slope))
        return self.head(x)


@torch.inference_mode()
def probabilities(model, X, batch_size=128, device='cpu'):
    import numpy as np
    model.eval()
    result = []
    for start in range(0, len(X), batch_size):
        batch = torch.as_tensor(X[start:start + batch_size, None],
                                dtype=torch.float32, device=device)
        result.append(model(batch).sigmoid()[:, 0].cpu().numpy())
    return np.concatenate(result)
