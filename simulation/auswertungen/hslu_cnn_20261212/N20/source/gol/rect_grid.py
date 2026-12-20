"""Rectangular validation and decoding for bounded local repair."""
import numpy as np
from .core import validate_grid


def validate_rect(board):
    board = validate_grid(board)
    if min(board.shape) < 3:
        raise ValueError('Both dimensions must be at least three')
    return board.copy()


def decode_rect(model, shape):
    truth = {abs(v): v > 0 for v in model}
    count = shape[0] * shape[1]
    if any(v not in truth for v in range(1, count + 1)):
        raise RuntimeError('Incomplete cell assignment')
    return np.array([truth[v] for v in range(1, count + 1)], dtype=np.uint8).reshape(shape)
