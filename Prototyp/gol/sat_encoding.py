"""Direkte CNF fuer einen Life-Schritt: keine Hilfs- oder Zielvariablen.

Zelle (r,c) des Vorgaengers hat die Variable 1 + r*N + c.
Fuer jede Zielzelle werden alle lokalen Belegungen verboten, deren
B3/S23-Ergebnis nicht ihrem bekannten Zielbit entspricht. Eine verbotene
Belegung (x1,x2,x3)=(1,0,1) wird z.B. durch [-1,2,-3] ausgeschlossen.
Die UND-Verknuepfung aller lokalen Klauseln erzwingt das gesamte Ziel.
"""
from itertools import product

import numpy as np
from pysat.formula import CNF
from .core import Boundary, validate_grid


def validate_target(target):
    """Vor Konvertierung pruefen; N>=3 verhindert mehrfach belegte Wrap-Nachbarn."""
    target = validate_grid(target)
    if target.shape[0] != target.shape[1] or target.shape[0] < 3:
        raise ValueError('SAT erwartet ein quadratisches binaeres Board mit N >= 3.')
    return target.copy()


def cell_variable(r, c, n):
    return 1 + r*n + c


def local_clauses(n, r, c, target_bit, boundary):
    """CNF einer einzelnen Zielzelle, mit Konstanten fuer Aussen-Nachbarn.

    Torus: Koordinaten modulo N, auch diagonal. Fixed-Live: jede ausserhalb
    liegende Nachbarposition traegt 1 bei; sie ist keine SAT-Variable.
    Die N*N Zellen einschliesslich Kanten und Ecken bleiben dynamisch.
    """
    if not isinstance(boundary, Boundary):
        raise ValueError('Rand muss ein Boundary-Wert sein.')
    center = cell_variable(r, c, n)
    neighbors = []
    outside_ones = 0
    for dr, dc in product((-1, 0, 1), repeat=2):
        if dr == dc == 0:
            continue
        rr, cc = r+dr, c+dc
        if boundary is Boundary.WRAP:
            neighbors.append(cell_variable(rr % n, cc % n, n))
        elif 0 <= rr < n and 0 <= cc < n:
            neighbors.append(cell_variable(rr, cc, n))
        else:
            outside_ones += 1
    # Eine Fixed-Live-Ecke hat schon 5 lebendige Aussen-Nachbarn.
    # Ihr Nachfolger ist daher immer 0, unabhaengig vom Vorgaenger.
    if outside_ones > 3:
        return [[]] if target_bit else []  # leere Klausel = Widerspruch
    variables = [center] + neighbors
    clauses = []
    for values in product((0, 1), repeat=len(variables)):
        count = outside_ones + sum(values[1:])
        successor = int(count == 3 or (values[0] == 1 and count == 2))
        if successor != target_bit:
            # Genau diese lokale Belegung ausschliessen (De Morgan).
            clauses.append([-v if bit else v for v, bit in zip(variables, values)])
    return clauses


def encode_predecessor(target, boundary):
    """Liefert eine PySAT-CNF; Modelle entsprechen exakt den Vorgaengern."""
    target = validate_target(target)
    if not isinstance(boundary, Boundary):
        raise ValueError('Rand muss ein Boundary-Wert sein.')
    n = len(target)
    cnf = CNF()
    # Tautologien deklarieren ALLE N*N Variablen, auch falls eine Variable
    # zufaellig in keiner wirksamen Bedingung vorkommt. Keine Einschraenkung.
    for var in range(1, n*n+1):
        cnf.append([var, -var])
    for r in range(n):
        for c in range(n):
            cnf.extend(local_clauses(n, r, c, int(target[r, c]), boundary))
    return cnf


def decode_model(model, n):
    """Positive Zellliterale -> 1, negative -> 0; Modellreihenfolge egal."""
    truth = {abs(lit): lit > 0 for lit in model}
    if any(v not in truth for v in range(1, n*n+1)):
        raise RuntimeError('Solver lieferte keine vollstaendige Zellbelegung.')
    return np.array([truth[v] for v in range(1, n*n+1)], dtype=np.uint8).reshape(n, n)


def blocking_clause(board):
    """Verbietet genau dieses Board; blockiert nur die N*N Zellvariablen."""
    return [-v if bit else v for v, bit in enumerate(board.ravel(), start=1)]
