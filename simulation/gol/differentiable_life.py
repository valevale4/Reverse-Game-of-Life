"""Eigene differenzierbare Ein-Schritt-Life-Regel, ohne trainierbare Parameter.

Unabhaengige Bernoulli-Zellen: P(Folge=1) = P(K=3) + p_Zentrum*P(K=2).
Die Nachbarzahlverteilung wird per Faltung von Bernoulli-Polynomen berechnet.
Auf binaeren Eingaben ist dies exakt B3/S23; im Inneren des Einheitswuerfels
ist es eine probabilistische Erweiterung, kein binaerer Life-Zustand.
"""
import torch
from torch.nn import functional as F


def soft_life(probabilities, condition):
    p = probabilities
    if p.ndim != 4 or p.shape[1] != 1 or min(p.shape[-2:]) < 3:
        raise ValueError('Erwarte (Batch,1,N,N), N >= 3')
    if condition == 'torus':
        padded = F.pad(p, (1, 1, 1, 1), mode='circular')
    elif condition == 'fixed_live':
        padded = F.pad(p, (1, 1, 1, 1), value=1.0)
    else:
        raise ValueError(f'Unbekannter Rand: {condition}')
    h, w = p.shape[-2:]
    # Nur Wahrscheinlichkeiten fuer exakt 0,1,2,3 Nachbarn sind erforderlich.
    distribution = [torch.ones_like(p)] + [torch.zeros_like(p) for _ in range(3)]
    for dr in range(3):
        for dc in range(3):
            if dr == dc == 1:
                continue
            neighbor = padded[:, :, dr:dr+h, dc:dc+w]
            previous = distribution
            distribution = [previous[0]*(1-neighbor)] + [
                previous[k]*(1-neighbor) + previous[k-1]*neighbor for k in range(1, 4)]
    return distribution[3] + p*distribution[2]


def rule_loss(probabilities, target, condition, binary_weight=0.01):
    """Kein gespeicherter Vorgaenger geht in diesen Loss ein."""
    forward = soft_life(probabilities, condition)
    forward_loss = F.binary_cross_entropy(forward.clamp(1e-6, 1-1e-6), target)
    binary_loss = (4*probabilities*(1-probabilities)).mean()
    return forward_loss + binary_weight*binary_loss, forward_loss, binary_loss
