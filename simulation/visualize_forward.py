"""
visualize_forward.py -- Vorwaerts-Animation (zum Zeigen/Praesentieren)
=====================================================================

Nicht interaktiv: laeuft von allein durch und kann als GIF/MP4 gespeichert
werden. Fuer die Praesentation des Projekts gedacht -- zum Ausprobieren und
Zellen-Anklicken ist ``interactive_life.py`` da.

Beispiele
---------
    # Fenster, beide Raender nebeneinander, Zufallsstart
    python3 visualize_forward.py --compare --init random --steps 80

    # GIF fuer Folien (braucht keinen Bildschirm, laeuft auch per SSH)
    python3 visualize_forward.py --compare --init random --steps 60 --save life.gif

    # nur ein Rand, mit Bevoelkerungskurve darunter
    python3 visualize_forward.py --boundary wrap --init glider --steps 60 --plot

Optionen: --init random|glider|blinker|block|toad, --density, --seed,
--interval (ms pro Bild), --size.
"""

from __future__ import annotations

import argparse

import matplotlib
import numpy as np

from gol.core import (Boundary, step, random_state, SIZE,
                      GLIDER, BLINKER, BLOCK, TOAD)

GREEN = "#3ddc84"
AMBER = "#ffb454"
BG = "#0b0d0c"
PANEL = "#111512"
LINE = "#232a24"
TEXT = "#d9e2da"
TEXT_DIM = "#7d8c81"
DEAD = "#171c18"

PATTERNS = {"glider": GLIDER, "blinker": BLINKER, "block": BLOCK, "toad": TOAD}


def initial_grid(size: int, init: str, seed: int, density: float) -> np.ndarray:
    if init == "random":
        return random_state(size, density, np.random.default_rng(seed))
    pattern = PATTERNS[init]
    grid = np.zeros((size, size), dtype=np.uint8)
    h, w = pattern.shape
    r0, c0 = (size - h) // 2, (size - w) // 2
    grid[r0:r0 + h, c0:c0 + w] = pattern
    return grid


def _style_board(ax, size, color):
    from matplotlib.colors import ListedColormap  # noqa: F401  (Lesbarkeit)
    ax.set_facecolor(PANEL)
    ax.set_xticks(np.arange(-0.5, size, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, size, 1), minor=True)
    ax.grid(which="minor", color=LINE, linewidth=0.5)
    ax.tick_params(which="both", bottom=False, left=False,
                   labelbottom=False, labelleft=False)
    for spine in ax.spines.values():
        spine.set_color(color)


def run(boundaries, init, steps, seed, density, interval, save, size, plot):
    if save:
        matplotlib.use("Agg")          # ohne Bildschirm speicherbar
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.animation import FuncAnimation, PillowWriter

    plt.rcParams["toolbar"] = "none"
    start = initial_grid(size, init, seed, density)
    grids = {b: start.copy() for b in boundaries}
    colors = {Boundary.WRAP: GREEN, Boundary.FIXED_ONES: AMBER}
    names = {Boundary.WRAP: "Rand: wrap", Boundary.FIXED_ONES: "Rand: feste 1en"}
    pops = {b: [int(start.sum())] for b in boundaries}

    n = len(boundaries)
    rows = 2 if plot else 1
    fig, axes = plt.subplots(rows, n, figsize=(5 * n, 5.4 + (2.2 if plot else 0)),
                             facecolor=BG, squeeze=False)
    board_axes = axes[0]
    ims, titles, lines, plot_axes = {}, {}, {}, {}

    for ax, b in zip(board_axes, boundaries):
        ims[b] = ax.imshow(grids[b], cmap=ListedColormap([DEAD, colors[b]]),
                           vmin=0, vmax=1, interpolation="nearest")
        _style_board(ax, size, colors[b])
        titles[b] = ax.set_title("", color=colors[b], fontsize=10, family="monospace")

    if plot:
        for ax, b in zip(axes[1], boundaries):
            ax.set_facecolor(PANEL)
            ax.set_xlim(0, steps)
            ax.set_ylim(0, size * size)
            ax.tick_params(colors=TEXT_DIM, labelsize=8)
            for spine in ax.spines.values():
                spine.set_color(LINE)
            ax.set_xlabel("Generation", color=TEXT_DIM, fontsize=8, family="monospace")
            ax.set_ylabel("Bevoelkerung", color=TEXT_DIM, fontsize=8, family="monospace")
            lines[b], = ax.plot([], [], color=colors[b], linewidth=1.4)
            plot_axes[b] = ax

    gen = {"t": 0}

    def update(_frame):
        if gen["t"] > 0:
            for b in boundaries:
                grids[b] = step(grids[b], b)
                pops[b].append(int(grids[b].sum()))
        for b in boundaries:
            ims[b].set_data(grids[b])
            titles[b].set_text(f"{names[b]}  |  Gen {gen['t']}  |  "
                               f"Bevoelkerung {int(grids[b].sum()):3d}/{size*size}")
            if plot:
                lines[b].set_data(range(len(pops[b])), pops[b])
        gen["t"] += 1
        return list(ims.values())

    anim = FuncAnimation(fig, update, frames=steps + 1, interval=interval, blit=False)
    fig.tight_layout()

    if save:
        fps = max(1, int(1000 / interval))
        anim.save(save, writer=PillowWriter(fps=fps))
        print(f"Gespeichert: {save}")
    else:
        plt.show()


def main():
    p = argparse.ArgumentParser(description="Vorwaerts-Animation von Game of Life.")
    p.add_argument("--boundary", choices=["wrap", "fixed_ones"], default="wrap")
    p.add_argument("--compare", action="store_true",
                   help="beide Raender nebeneinander, gleicher Startzustand")
    p.add_argument("--init", choices=["random", "glider", "blinker", "block", "toad"],
                   default="random")
    p.add_argument("--density", type=float, default=0.3)
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--interval", type=int, default=150, help="ms pro Bild")
    p.add_argument("--size", type=int, default=SIZE)
    p.add_argument("--plot", action="store_true",
                   help="Bevoelkerungskurve unter dem Brett mitzeichnen")
    p.add_argument("--save", type=str, default=None, help="z.B. life.gif")
    args = p.parse_args()

    boundaries = (list(Boundary) if args.compare
                  else [Boundary(args.boundary)])
    run(boundaries, args.init, args.steps, args.seed, args.density,
        args.interval, args.save, args.size, args.plot)


if __name__ == "__main__":
    main()
