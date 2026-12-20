"""
gol.dataset -- Datensaetze fuer Modelle
======================================

Zwei Aufgaben:

* **forward**  : Zustand t  ->  Zustand t+1.
  Deterministisch und lokal, ein kleines CNN loest das perfekt. Gut als
  Sanity-Check: wer hier nicht ~100 % erreicht, hat einen Bug.

* **reverse**  : Zustand t+1  ->  Zustand t.
  Das ist die Aufgabe, die mit dem SAT-Solver verglichen wird. NP-hart,
  und -- entscheidend -- **nicht eindeutig**.

Warum die Nicht-Eindeutigkeit alles aendert
-------------------------------------------
Ein Zielzustand hat oft viele gueltige Vorgaenger. Der Datensatz enthaelt
aber nur den einen, aus dem er erzeugt wurde. Ein Modell, das einen
*anderen*, genauso gueltigen Vorgaenger vorhersagt, wird von einem
naiven "Vorhersage == Label"-Vergleich als falsch gewertet, obwohl es die
Aufgabe geloest hat.

Die richtige Metrik ist deshalb ``step(vorhersage) == ziel``, also
Verifikation durch Vorwaertsrechnen -- siehe ``evaluate_reverse``. Der
Label-Vergleich wird zusaetzlich mitgefuehrt, aber nur als Nebeninfo.
Genau an dieser Stelle ist der Vergleich mit SAT fair: der Solver liefert
per Konstruktion immer einen gueltigen Vorgaenger, das Modell nicht.

Verteilung der Startzustaende
-----------------------------
``burn_in`` laesst die Zufallsbretter erst einige Schritte laufen, bevor
ein Paar entnommen wird. Gleichverteiltes Rauschen sieht anders aus als
echte Life-Zustaende (Rauschen ist voller lokal unmoeglicher Muster), und
ein auf Rauschen trainiertes Modell bricht auf echten Zustaenden ein.
Fuer einen ehrlichen Vergleich sollten Trainings- und Testverteilung
dieselbe sein -- und am besten die, die im Einsatz vorkommt.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .core import Boundary, SIZE, step_batch, random_state


@dataclass
class Dataset:
    """X -> y, plus Metadaten, die fuer die Auswertung gebraucht werden."""
    X: np.ndarray            # (N, size, size) Eingabe
    y: np.ndarray            # (N, size, size) Ziel-Label
    boundary: Boundary
    task: str                # "forward" oder "reverse"

    def __len__(self) -> int:
        return len(self.X)

    def split(self, test_frac: float = 0.2, seed: int = 0
              ) -> Tuple["Dataset", "Dataset"]:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(self.X))
        cut = int(len(idx) * (1 - test_frac))
        tr, te = idx[:cut], idx[cut:]
        return (Dataset(self.X[tr], self.y[tr], self.boundary, self.task),
                Dataset(self.X[te], self.y[te], self.boundary, self.task))

    def save(self, path: str) -> None:
        np.savez_compressed(path, X=self.X, y=self.y,
                            boundary=self.boundary.value, task=self.task)

    @classmethod
    def load(cls, path: str) -> "Dataset":
        d = np.load(path)
        return cls(d["X"], d["y"], Boundary(str(d["boundary"])), str(d["task"]))

    def __repr__(self) -> str:
        return (f"Dataset(task={self.task}, boundary={self.boundary.value}, "
                f"n={len(self.X)}, shape={self.X.shape[1:]})")


def make_dataset(n: int,
                 boundary: Boundary,
                 task: str = "reverse",
                 size: int = SIZE,
                 density_range: Tuple[float, float] = (0.15, 0.5),
                 burn_in: int = 2,
                 seed: Optional[int] = None) -> Dataset:
    """Erzeugt ``n`` Paare.

    Es wird ein Zufallszustand gezogen, ``burn_in`` Schritte vorgerechnet
    (damit die Zustaende auf der Life-Mannigfaltigkeit liegen), und dann
    ein Paar (s, step(s)) entnommen. Fuer ``task="reverse"`` wird das Paar
    getauscht -- dadurch ist **jede** Instanz garantiert loesbar, was fuer
    den SAT-Vergleich wichtig ist: UNSAT-Faelle wuerden sonst die
    Laufzeitstatistik verzerren.
    """
    if task not in ("forward", "reverse"):
        raise ValueError("task muss 'forward' oder 'reverse' sein")

    rng = np.random.default_rng(seed)
    densities = rng.uniform(*density_range, size=n)
    states = np.stack([
        (rng.random((size, size)) < d).astype(np.uint8) for d in densities
    ])

    for _ in range(burn_in):
        states = step_batch(states, boundary)

    nxt = step_batch(states, boundary)

    if task == "forward":
        return Dataset(states, nxt, boundary, task)
    return Dataset(nxt, states, boundary, task)   # reverse: Ziel -> Vorgaenger


# --------------------------------------------------------------- Auswertung
@dataclass
class ReverseScore:
    """Ergebnis einer Rueckwaerts-Auswertung.

    ``validity`` ist die aussagekraeftige Zahl. ``label_match`` ist absichtlich
    getrennt ausgewiesen, weil sie durch die Mehrdeutigkeit nach unten
    verfaelscht ist und leicht falsch interpretiert wird.
    """
    validity: float          # Anteil, bei dem step(pred) == ziel  <- die Metrik
    label_match: float       # Anteil, bei dem pred == gespeichertes Label
    cell_accuracy: float     # zellenweise Uebereinstimmung mit dem Label
    mean_wrong_cells: float  # wie viele Zellen weicht step(pred) vom Ziel ab
    n: int

    def __repr__(self) -> str:
        return (f"ReverseScore(gueltig={self.validity:.1%}, "
                f"falsche Zellen nach Vorwaertsschritt={self.mean_wrong_cells:.1f}, "
                f"label-identisch={self.label_match:.1%}, "
                f"Zellen={self.cell_accuracy:.1%}, n={self.n})")


def evaluate_reverse(pred: np.ndarray, data: Dataset) -> ReverseScore:
    """Bewertet Vorhersagen fuer die Rueckwaertsaufgabe.

    ``pred`` sind vorhergesagte Vorgaenger (N, size, size) in 0/1.
    ``data.X`` sind die Zielzustaende, ``data.y`` die (einen) bekannten
    Vorgaenger.
    """
    if data.task != "reverse":
        raise ValueError("evaluate_reverse erwartet einen reverse-Datensatz")
    pred = np.asarray(pred, dtype=np.uint8)

    forward = step_batch(pred, data.boundary)
    valid = np.all(forward == data.X, axis=(1, 2))
    exact = np.all(pred == data.y, axis=(1, 2))
    # Abgestuftes Signal: bei 0 % Gueltigkeit sagt die Rate allein nichts
    # mehr darueber aus, ob ein Modell knapp daneben liegt oder voellig.
    wrong = (forward != data.X).sum(axis=(1, 2))

    return ReverseScore(
        validity=float(valid.mean()),
        label_match=float(exact.mean()),
        cell_accuracy=float((pred == data.y).mean()),
        mean_wrong_cells=float(wrong.mean()),
        n=len(pred),
    )


def evaluate_forward(pred: np.ndarray, data: Dataset) -> float:
    """Anteil vollstaendig korrekter Bretter fuer die Vorwaertsaufgabe.

    Hier ist die Abbildung eindeutig, also ist der Label-Vergleich korrekt.
    """
    pred = np.asarray(pred, dtype=np.uint8)
    return float(np.all(pred == data.y, axis=(1, 2)).mean())


# ------------------------------------------------- Statistik zur Mehrdeutigkeit
def predecessor_stats(data: Dataset, n_samples: int = 20,
                      limit: int = 200) -> dict:
    """Vorgaengerzahlen; bei Limit nur Untergrenzen, keine exakten Schaetzungen."""
    from .sat import LifeSAT
    idx = np.linspace(0, len(data.X)-1, min(n_samples, len(data.X))).astype(int)
    results = [LifeSAT(data.X[i], data.boundary).enumerate_predecessors(limit=limit) for i in idx]
    if not results:
        return {"n_samples": 0}
    counts = np.array([r.count for r in results])
    return {
        "n_samples": len(results),
        "min_found": int(counts.min()),
        "median_found": float(np.median(counts)),
        "mean_found": float(counts.mean()),
        "max_found": int(counts.max()),
        "incomplete_counts": sum(not r.complete for r in results),
        "note": "Fundzahlen sind bei unvollstaendiger Enumeration nur Untergrenzen.",
    }
