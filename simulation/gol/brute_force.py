"""Vollstaendige Referenzsuche: jeder Kandidat geht durch gol.core.step.

Keine SAT-Abhaengigkeit, keine Sucheinschraenkung anhand lebendiger Zielecken.
Kandidatenindex: Bit r*N+c ist die Zelle [r,c] (kleinstes Bit oben links).
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import signal
import sys
import time
import warnings

import numpy as np
import scipy

from .core import Boundary, step, validate_grid

BOUNDARIES = {"torus": Boundary.WRAP, "fixed_live": Boundary.FIXED_ONES}


def candidate_board(index: int, n: int) -> np.ndarray:
    """Binaerdarstellung zeilenweise, niedrigstes Bit zuerst; keine Duplikate."""
    return np.fromiter(((index >> bit) & 1 for bit in range(n*n)),
                       dtype=np.uint8, count=n*n).reshape(n, n)


def make_target(n: int, seed: int, force_zero_corners: bool = False,
                manual_target=None) -> np.ndarray:
    if n < 3:
        raise ValueError("N muss mindestens 3 sein (acht verschiedene Torus-Nachbarn)")
    if manual_target is None:
        # Explizit PCG64 und p=0.5; kein vorgaengiges Forward-Rechnen.
        rng = np.random.Generator(np.random.PCG64(seed))
        target = (rng.random((n, n)) < 0.5).astype(np.uint8)
        if force_zero_corners:
            target[0, 0] = target[0, -1] = target[-1, 0] = target[-1, -1] = 0
    else:
        target = validate_grid(manual_target).copy()
        if target.shape != (n, n):
            raise ValueError(f"Manuelles Ziel muss Form {(n,n)} haben")
        if force_zero_corners and any(target[r, c] for r, c in
                                     ((0,0),(0,-1),(-1,0),(-1,-1))):
            warnings.warn("Manuelles Ziel hat lebendige Ecke(n). Board bleibt unveraendert.",
                          UserWarning, stacklevel=2)
    return target


def load_target(path: Path):
    """JSON-Matrix oder Text mit durch Leerzeichen getrennten 0/1-Werten."""
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    return [[int(v) for v in row.split()] for row in text.splitlines() if row.strip()]


def environment_info() -> dict:
    # /proc ist optional. Unter Windows liefert platform.processor den CPU-Namen.
    cpu = platform.processor()
    proc = Path("/proc/cpuinfo")
    if proc.exists():
        for line in proc.read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    return {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
            "platform": platform.platform(), "cpu": cpu,
            "logical_cpu_count": os.cpu_count(), "search_workers": 1,
            "code_sha256": {f: hashlib.sha256(Path(__file__).with_name(f).read_bytes()).hexdigest()
                            for f in ("core.py", "brute_force.py")}}


def _validate_limits(max_runtime_seconds, progress_interval_seconds):
    if max_runtime_seconds is not None and (
            not math.isfinite(max_runtime_seconds) or max_runtime_seconds < 0):
        raise ValueError("Zeitlimit muss endlich und >= 0 sein, oder None")
    if not math.isfinite(progress_interval_seconds) or progress_interval_seconds <= 0:
        raise ValueError("Fortschrittsintervall muss endlich und > 0 sein")


def search(target, boundary: Boundary, output_path: Path, metadata: dict,
           max_runtime_seconds=None, progress_interval_seconds=1.0,
           stop_requested=lambda: False, quiet=False) -> dict:
    """Ein Randlauf; Loesungen direkt in eine JSON-Datei schreiben.

    Rueckgabe enthaelt Metadaten/Zusammenfassung, aber keine Boardliste im RAM.
    Ctrl+C wird in run_experiment in ein Stop-Flag uebersetzt: Kandidaten und
    JSON-Eintraege werden dadurch nicht mitten im Schreiben unterbrochen.
    """
    _validate_limits(max_runtime_seconds, progress_interval_seconds)
    target = validate_grid(target).copy()
    n = len(target)
    if n < 3 or target.shape != (n, n):
        raise ValueError("Quadratisches Ziel mit N >= 3 erforderlich")
    boundary_name = next(k for k, v in BOUNDARIES.items() if v is boundary)
    total = 1 << (n*n)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial = output_path.with_suffix(".json.partial")
    # Nie bestehende Messungen ueberschreiben.
    if output_path.exists():
        raise FileExistsError(output_path)
    info = dict(metadata, schema_version=1, grid_size=n, boundary=boundary_name,
                target_board=target.tolist(), total_candidates=total,
                max_runtime_seconds=max_runtime_seconds,
                progress_interval_seconds=progress_interval_seconds, quiet=quiet,
                candidate_order="ascending integer; bit r*N+c maps to board[r][c]",
                started_at_utc=datetime.now(timezone.utc).isoformat())
    checked = found = 0
    first = None
    reason = None
    with partial.open("x", encoding="utf-8", newline="\n") as f:
        # JSON-Schluesselreihenfolge ist irrelevant. Die Zusammenfassung folgt
        # nach dem Array, damit unbegrenzt viele Funde gestreamt werden koennen.
        f.write(json.dumps(info, ensure_ascii=False, indent=2)[:-2])
        f.write(',\n  "predecessors": [\n')
        start = time.perf_counter()
        next_progress = start + progress_interval_seconds
        for index in range(total):
            now = time.perf_counter()
            if stop_requested():
                reason = "manual_interrupt"
                break
            if max_runtime_seconds is not None and now-start >= max_runtime_seconds:
                reason = "timeout"
                break
            candidate = candidate_board(index, n)
            matches = np.array_equal(step(candidate, boundary), target)
            if matches:
                elapsed = time.perf_counter()-start
                record = {"solution_number": found+1, "candidate_index": index,
                          "time_found_seconds": elapsed, "board": candidate.tolist()}
                encoded = json.dumps(record, separators=(",", ":"))
                f.write((",\n" if found else "") + "    " + encoded)
                found += 1
                if first is None:
                    first = elapsed
            checked += 1
            now = time.perf_counter()
            if not quiet and now >= next_progress:
                elapsed = now-start
                speed = checked/elapsed
                remaining = (total-checked)/speed
                print(f"{boundary_name} N={n} seed={info.get('seed')} | "
                      f"{checked:,}/{total:,} ({checked/total:.1%}) | "
                      f"Funde {found} | {elapsed:.2f}s | {speed:,.0f}/s | "
                      f"Rest ca. {remaining:.1f}s", flush=True)
                next_progress = now + progress_interval_seconds
        elapsed = time.perf_counter()-start
        complete = checked == total
        summary = {"checked_candidates": checked, "complete_enumeration": complete,
                   "has_predecessor": True if found else (False if complete else None),
                   "predecessor_count": found,
                   "predecessor_count_is_exact": complete,
                   "exact_predecessor_count": found if complete else None,
                   "time_to_first_predecessor_seconds": first,
                   "total_runtime_seconds": elapsed,
                   "candidates_per_second": checked/elapsed if elapsed else 0.0,
                   "estimated_full_runtime_seconds": total*elapsed/checked if checked else None,
                   "abort_reason": None if complete else reason,
                   "timing_scope": "enumeration including validation, generation, comparison, solution writes and progress; excluding setup and final JSON close"}
        f.write('\n  ],\n')
        f.write(json.dumps(summary, ensure_ascii=False, indent=2)[2:])
        f.write('\n')
    # Nur fertige, syntaktisch vollstaendige JSON-Dateien erhalten Endnamen.
    partial.replace(output_path)
    return dict(info, **summary, output_path=str(output_path))


def run_experiment(n=4, seed=42, manual_target=None, target_name="manual",
                   force_zero_corners=False, max_runtime_seconds=None,
                   progress_interval_seconds=1.0, output_dir="results", quiet=False,
                   boundary_order=("torus", "fixed_live")) -> list[dict]:
    """Ein identisches Ziel, zwei separate Suchen mit gleichem Zeitbudget.

    Ctrl+C beendet den gesamten Versuch: der zweite Lauf wird ggf. als
    ungeprueft mit unbekanntem Ergebnis gespeichert. Timeout gilt pro Rand.
    """
    _validate_limits(max_runtime_seconds, progress_interval_seconds)
    if tuple(sorted(boundary_order)) != ("fixed_live", "torus"):
        raise ValueError("Beide Randbedingungen genau einmal angeben")
    target = make_target(n, seed, force_zero_corners, manual_target)
    target_hash = hashlib.sha256(target.tobytes()).hexdigest()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    label = (f"seed{seed}" if manual_target is None else
             re.sub(r"[^A-Za-z0-9_-]", "_", target_name) or "manual")
    prefix = f"N{n}_{label}" + ("_zeroCorners" if force_zero_corners else "")
    prefix += f"_{target_hash[:8]}_{run_id}"
    metadata = {"experiment_id": run_id, "seed": seed if manual_target is None else None,
                "manual_target": manual_target is not None, "target_name": label,
                "force_zero_corners": bool(force_zero_corners),
                "target_sha256": target_hash,
                "target_generation": "manual unchanged" if manual_target is not None else
                                     "numpy PCG64 random < 0.5; optionally zero corners",
                "boundary_order": list(boundary_order), "environment": environment_info()}
    stopped = False
    def on_interrupt(signum, frame):
        nonlocal stopped
        stopped = True
    # signal.signal ist nur im Hauptthread erlaubt; der CLI benutzt diesen.
    old_handler = signal.signal(signal.SIGINT, on_interrupt)
    results = []
    try:
        if not quiet:
            print("Zielboard (identisch fuer beide Raender):\n", target, flush=True)
        for position, name in enumerate(boundary_order, 1):
            path = Path(output_dir) / f"{prefix}_{name}.json"
            result = search(target, BOUNDARIES[name], path,
                            dict(metadata, run_position=position), max_runtime_seconds,
                            progress_interval_seconds, lambda: stopped, quiet)
            results.append(result)
            if not quiet:
                count = result['predecessor_count']
                statement = (f"Exakt {count} Vorgaenger." if result['complete_enumeration'] else
                             f"Mindestens {count} Vorgaenger; Gesamtzahl unbekannt." if count else
                             "Bisher kein Vorgaenger gefunden; Existenz unbekannt.")
                print(f"{name}: {statement} Dauer {result['total_runtime_seconds']:.3f}s; "
                      f"erster Fund {result['time_to_first_predecessor_seconds']}s\n{path}", flush=True)
    finally:
        signal.signal(signal.SIGINT, old_handler)
    return results
