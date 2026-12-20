"""
gol.core -- Spiel-Engine
========================

Vektorisierte Game-of-Life-Engine fuer variable Brettgroessen (Standard 20x20) mit zwei Randtypen.

Randbedingungen
---------------
* ``Boundary.WRAP``       -- torusfoermig: obere/untere und linke/rechte Kante
                             sind benachbart, z.B. (10, 19) grenzt an (10, 0).
* ``Boundary.FIXED_ONES`` -- das Brett ist von einem unendlichen Rand aus
                             lebenden Zellen (1) umgeben.

``step()`` ist eine reine Funktion (kein versteckter Zustand). Genau das
braucht die SAT-Kodierung: die Uebergangsrelation muss Zelle fuer Zelle
exakt reproduzierbar sein, und fuer ML-Experimente muessen Laeufe
deterministisch wiederholbar sein.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional, Tuple, List

import numpy as np
from scipy.ndimage import convolve

SIZE = 20


class Boundary(Enum):
    """Randbedingung fuer das Zaehlen der Nachbarn."""
    WRAP = "wrap"
    FIXED_ONES = "fixed_ones"


_NEIGHBOR_KERNEL = np.array(
    [[1, 1, 1],
     [1, 0, 1],
     [1, 1, 1]],
    dtype=np.uint8,
)


def validate_grid(grid, ndim: int = 2) -> np.ndarray:
    """Binaere Eingabe pruefen, bevor umgewandelt wird (kein Abschneiden)."""
    grid = np.asarray(grid)
    if grid.ndim != ndim or any(d == 0 for d in grid.shape):
        raise ValueError(f"Erwarte nichtleeres {ndim}D-Array, bekam {grid.shape}")
    if not np.all((grid == 0) | (grid == 1)):
        raise ValueError("Zellwerte muessen ausschliesslich 0 oder 1 sein")
    # scipy gibt sonst bei bool-Eingaben auch bool-Nachbarzahlen zurueck.
    return grid.astype(np.uint8, copy=False)


def _counts(grid: np.ndarray, boundary: Boundary) -> np.ndarray:
    kernel = (_NEIGHBOR_KERNEL if grid.ndim == 2
              else _NEIGHBOR_KERNEL[np.newaxis, :, :])
    # Stapelachse: Kernelbreite 1, daher keine Vermischung von Boards.
    if boundary is Boundary.WRAP:
        return convolve(grid, kernel, mode="wrap")
    if boundary is Boundary.FIXED_ONES:
        return convolve(grid, kernel, mode="constant", cval=1)
    raise ValueError(f"Unbekannter Randtyp: {boundary!r}")


def neighbor_counts(grid: np.ndarray, boundary: Boundary) -> np.ndarray:
    """Acht Moore-Nachbarplaetze zaehlen, ohne die Zelle selbst."""
    return _counts(validate_grid(grid), boundary)


def _advance(grid: np.ndarray, boundary: Boundary) -> np.ndarray:
    """Einzige B3/S23-Regel fuer Einzelboards UND Stapel."""
    counts = _counts(grid, boundary)
    return ((counts == 3) | ((grid == 1) & (counts == 2))).astype(np.uint8)


def step(grid: np.ndarray, boundary: Boundary) -> np.ndarray:
    """Synchroner Schritt; Eingabe unveraendert, neues uint8-Board."""
    return _advance(validate_grid(grid), boundary)


def step_batch(grids: np.ndarray, boundary: Boundary) -> np.ndarray:
    """Dieselbe Regel fuer einen Stapel (Anzahl, Hoehe, Breite)."""
    return _advance(validate_grid(grids, ndim=3), boundary)


def random_state(size: int = SIZE, density: float = 0.3,
                 rng: Optional[np.random.Generator] = None) -> np.ndarray:
    rng = rng or np.random.default_rng()
    return (rng.random((size, size)) < density).astype(np.uint8)


class GameOfLife:
    """Zustandsbehafteter Wrapper um ``step`` mit Historie."""

    def __init__(self, size: int = SIZE, boundary: Boundary = Boundary.WRAP,
                 seed: Optional[int] = None):
        self.size = size
        self.boundary = boundary
        self._rng = np.random.default_rng(seed)
        self.grid = np.zeros((size, size), dtype=np.uint8)
        self.generation = 0
        self.history: List[np.ndarray] = [self.grid.copy()]

    # -------------------------------------------------------------- Aufbau
    def randomize(self, density: float = 0.3) -> "GameOfLife":
        self.grid = random_state(self.size, density, self._rng)
        self.generation = 0
        self.history = [self.grid.copy()]
        return self

    def set_state(self, grid: np.ndarray) -> "GameOfLife":
        grid = validate_grid(grid)
        if grid.shape != (self.size, self.size):
            raise ValueError(f"Erwarte Form {(self.size, self.size)}, bekam {grid.shape}")
        self.grid = grid.copy()
        self.generation = 0
        self.history = [self.grid.copy()]
        return self

    def place(self, pattern: np.ndarray, top_left: Tuple[int, int] = (0, 0)) -> "GameOfLife":
        r, c = top_left
        h, w = pattern.shape
        self.grid[r:r + h, c:c + w] = pattern
        self.history[-1] = self.grid.copy()
        return self

    # ------------------------------------------------------------ Schritte
    def step(self) -> np.ndarray:
        self.grid = step(self.grid, self.boundary)
        self.generation += 1
        self.history.append(self.grid.copy())
        return self.grid

    def run(self, n: int) -> np.ndarray:
        start = len(self.history) - 1
        for _ in range(n):
            self.step()
        return np.stack(self.history[start:])

    # ------------------------------------------------------------- Analyse
    def is_stable(self) -> bool:
        return len(self.history) >= 2 and np.array_equal(self.history[-1], self.history[-2])

    def is_periodic(self, max_period: int = 20) -> Optional[int]:
        current = self.history[-1]
        for k in range(1, min(max_period, len(self.history) - 1) + 1):
            if np.array_equal(current, self.history[-1 - k]):
                return k
        return None

    def population(self) -> int:
        return int(self.grid.sum())

    # ---------------------------------------------------------------- I/O
    def history_array(self) -> np.ndarray:
        return np.stack(self.history)

    def training_pairs(self) -> Tuple[np.ndarray, np.ndarray]:
        hist = self.history_array()
        return hist[:-1], hist[1:]

    def save_history(self, path: str) -> None:
        np.savez_compressed(path, history=self.history_array(),
                            boundary=self.boundary.value, size=self.size)

    @classmethod
    def load_history(cls, path: str) -> Tuple[np.ndarray, Boundary, int]:
        data = np.load(path)
        return data["history"], Boundary(str(data["boundary"])), int(data["size"])

    def __repr__(self) -> str:
        return (f"GameOfLife(size={self.size}, boundary={self.boundary.value}, "
                f"generation={self.generation}, population={self.population()})")


# --------------------------------------------------------- bekannte Muster
GLIDER = np.array([[0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=np.uint8)
BLINKER = np.array([[1, 1, 1]], dtype=np.uint8)
BLOCK = np.array([[1, 1], [1, 1]], dtype=np.uint8)
TOAD = np.array([[0, 1, 1, 1], [1, 1, 1, 0]], dtype=np.uint8)
