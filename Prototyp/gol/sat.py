"""Ein-Schritt-Reverse-Life mit PySAT/CaDiCaL und verbindlicher Forward-Pruefung.

Encoding: sat_encoding.py. Alle Suchen besitzen ihren eigenen Solver und
schliessen ihn per Kontextmanager, auch bei Fehlern. Kein alter Totalizer.
"""
from dataclasses import dataclass
from time import perf_counter

import numpy as np
from pysat.solvers import Solver
from .core import step
from .sat_encoding import validate_target, encode_predecessor, decode_model, blocking_clause

DEFAULT_SOLVER = 'cadical300'  # CaDiCaL 3.0.0, explizit reproduzierbare Auswahl


@dataclass
class SolveResult:
    status: str                       # SAT / UNSAT / UNKNOWN
    state: np.ndarray | None
    seconds: float
    n_vars: int
    n_clauses: int

    @property
    def sat(self):
        """True / False / None. UNKNOWN ist niemals UNSAT."""
        return {'SAT': True, 'UNSAT': False, 'UNKNOWN': None}[self.status]


@dataclass
class EnumerationResult:
    states: list[np.ndarray]
    complete: bool                     # nur True nach abschliessendem UNSAT
    stop_reason: str                   # exhausted / limit / conflict_budget
    seconds: float

    @property
    def count(self):
        return len(self.states)

    @property
    def exact_count(self):
        return self.count if self.complete else None

    @property
    def status(self):
        # UNSAT nach Blocking bedeutet nur: keine WEITEREN Loesungen.
        return 'SAT' if self.states else 'UNSAT' if self.complete else 'UNKNOWN'


def _positive_integer(value, name):
    if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 1):
        raise ValueError(f'{name} muss eine positive ganze Zahl oder None sein.')


class LifeSAT:
    """Ein Ziel, ein Rand, genau ein Schritt. Standard: CaDiCaL 3.0.0.

    solve() findet eine Loesung; enumerate_predecessors(limit=None) alle.
    Ein positives limit liefert hoechstens so viele Loesungen. Wird es
    erreicht, ist die Zahl nur eine Untergrenze (kein zusaetzlicher SAT-Aufruf).
    conf_budget begrenzt Konflikte pro Solveraufruf, NICHT Sekunden.
    """
    def __init__(self, target, boundary, solver_name=DEFAULT_SOLVER):
        self.target = validate_target(target)
        self.boundary = boundary
        self.size = len(self.target)
        self.solver_name = solver_name
        self.cnf = encode_predecessor(self.target, boundary)

    def _checked_board(self, model):
        board = decode_model(model, self.size)
        # Vorhandene, unveraenderte Forward-Engine als zweite Umsetzung.
        if not np.array_equal(step(board, self.boundary), self.target):
            raise RuntimeError('SAT-Validierung fehlgeschlagen: Forward(Vorgaenger) != Ziel.')
        return board

    @staticmethod
    def _solve(solver, conf_budget):
        if conf_budget is None:
            return solver.solve()
        solver.conf_budget(conf_budget)
        return solver.solve_limited()

    def solve(self, hint=None, conf_budget=None):
        _positive_integer(conf_budget, 'conf_budget')
        if hint is not None:
            hint = validate_target(hint)
            if hint.shape != self.target.shape:
                raise ValueError('Hinweis und Ziel muessen dieselbe Groesse haben.')
        start = perf_counter()
        with Solver(name=self.solver_name) as solver:
            # add_clause akzeptiert auch []; der Bootstrap von PySAT 1.9.dev15
            # greift dagegen ungeschuetzt auf clause[0] zu.
            for clause in self.cnf.clauses:
                solver.add_clause(clause)
            if hint is not None:
                # Nur eine Suchpraeferenz fuer die bestehende Hybrid-Demo.
                solver.set_phases([-lit for lit in blocking_clause(hint)])
            raw = self._solve(solver, conf_budget)
            board = self._checked_board(solver.get_model()) if raw is True else None
        status = 'SAT' if raw is True else 'UNSAT' if raw is False else 'UNKNOWN'
        return SolveResult(status, board, perf_counter()-start, self.size**2, len(self.cnf.clauses))

    def enumerate_predecessors(self, limit=10, conf_budget=None):
        _positive_integer(limit, 'limit')
        _positive_integer(conf_budget, 'conf_budget')
        start = perf_counter()
        found = []
        complete = False
        reason = 'limit'
        with Solver(name=self.solver_name) as solver:
            # add_clause akzeptiert auch []; der Bootstrap von PySAT 1.9.dev15
            # greift dagegen ungeschuetzt auf clause[0] zu.
            for clause in self.cnf.clauses:
                solver.add_clause(clause)
            while limit is None or len(found) < limit:
                raw = self._solve(solver, conf_budget)
                if raw is False:
                    complete, reason = True, 'exhausted'
                    break
                if raw is None:
                    reason = 'conflict_budget'
                    break
                board = self._checked_board(solver.get_model())
                found.append(board)
                solver.add_clause(blocking_clause(board))
        return EnumerationResult(found, complete, reason, perf_counter()-start)


def find_predecessor(target, boundary, solver_name=DEFAULT_SOLVER):
    return LifeSAT(target, boundary, solver_name).solve()


def is_garden_of_eden(target, boundary):
    """Bezieht sich nur auf dieses endliche Grid unter diesem Rand."""
    result = find_predecessor(target, boundary)
    if result.status == 'UNKNOWN':
        raise RuntimeError('Lösbarkeit unentschieden.')
    return result.status == 'UNSAT'
