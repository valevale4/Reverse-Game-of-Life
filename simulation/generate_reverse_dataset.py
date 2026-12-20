"""Erreichbare Reverse-Life-Daten mit zielgruppierten Train/Val/Test-Splits.

Im Projektordner ausfuehren: python generate_reverse_dataset.py --n 5
X = Ziel, y = ein bekannter Vorgaenger. Keine SAT-Abhaengigkeit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile
import shutil
import time

import numpy as np
from gol.core import Boundary, step_batch

BOUNDARIES = {"torus": Boundary.WRAP, "fixed_live": Boundary.FIXED_ONES}
SPLITS = ("train", "validation", "test")


def target_id(board):
    """Identitaet ohne Rand: gleiches Ziel bleibt auch randuebergreifend zusammen."""
    shape = np.asarray(board.shape, dtype="<u4").tobytes()
    return hashlib.sha256(shape + np.asarray(board, dtype=np.uint8).tobytes()).hexdigest()


def unique_targets(X, y, probabilities, seeds, seed):
    """Pro Ziel genau ein zufaellig gewaehltes beobachtetes Paar behalten.

    Vor dem Entfernen mischen: keine systematische Bevorzugung der zuerst
    abgearbeiteten Ausgangsdichte. Keine Gleichverteilung ueber alle Vorgaenger.
    """
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, 9173])))
    seen, selected = set(), []
    for i in rng.permutation(len(X)):
        key = X[i].tobytes()
        if key not in seen:
            seen.add(key)
            selected.append(i)
    selected = np.array(selected, dtype=np.int64)
    return X[selected], y[selected], probabilities[selected], seeds[selected]


def assign_splits(datasets, split_seed, fractions):
    """Dichtestratifizierte Aufteilung eindeutiger Ziele mit gerundeten Quoten.

    Gruppierung nach Zieldichte und Vorkommen in den Randbedingungen. So bleibt
    ein gemeinsames Ziel auch randuebergreifend im gleichen Split und jeder
    Rand erhaelt ungefaehr die gewuenschten Anteile. Keine Dichte wird aufgefuellt.
    Neue/erweiterte Daten koennen die Zuordnung veraendern: Testdateien einfrieren!
    """
    targets = {}
    for name, (X, y, probabilities, seeds, ids) in datasets.items():
        for board, identifier in zip(X, ids):
            # Exakte ganzzahlige Berechnung der Klassen [0,.1), ... [.9,1].
            density_bin = min(9, 10 * int(board.sum()) // board.size)
            if identifier not in targets:
                targets[identifier] = (density_bin, [])
            targets[identifier][1].append(name)
    strata = {}
    for identifier, (density_bin, names) in targets.items():
        strata.setdefault((density_bin, tuple(sorted(names))), []).append(identifier)
    rng = np.random.Generator(np.random.PCG64(split_seed))
    assignment = {}
    for key in sorted(strata):
        ids = np.array(sorted(strata[key]))
        ids = ids[rng.permutation(len(ids))]
        raw = len(ids) * np.asarray(fractions)
        sizes = np.floor(raw).astype(int)
        # Largest-remainder: alle Ziele genau einmal, kleine Rundungsabweichungen.
        order = np.argsort(-(raw - sizes), kind="stable")
        sizes[order[:len(ids) - int(sizes.sum())]] += 1
        start = 0
        for split, size in enumerate(sizes):
            for identifier in ids[start:start + size]:
                assignment[identifier] = split
            start += size
    return assignment


def generate(n, count, densities, seed, boundary):
    """Gleiche Vorgaenger fuer beide Raender; unabhaengiger Strom pro Dichte.

    Gespeicherte seed-Werte rekonstruieren jeden einzelnen Versuch zusammen
    mit n, generation_seed und source_probability exakt.
    """
    predecessors, probabilities, sample_seeds = [], [], []
    for probability in densities:
        # IEEE-754-Bits vermeiden Seed-Abhaengigkeit von der Listenreihenfolge.
        words = np.frombuffer(np.float64(probability).astype("<f8").tobytes(), dtype="<u4")
        for sample_seed in range(count):
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(
                [seed, n, int(words[0]), int(words[1]), sample_seed])))
            predecessors.append((rng.random((n, n)) < probability).astype(np.uint8))
            probabilities.append(probability)
            sample_seeds.append(sample_seed)
    y = np.stack(predecessors)
    X = step_batch(y, boundary)
    return X, y, np.array(probabilities), np.array(sample_seeds, dtype=np.int64)


def generate_until_unique(n, target_count, densities, seed, boundary, time_limit):
    """Kleine Batches nachliefern, nur neue Ziele behalten, Zeit pro Rand.

    Seed-Schema wie generate(); sample_seed steigt pro Dichte immer weiter.
    Erster beobachteter Vorgaenger wird gespeichert. Speicherbedarf haengt
    von der Zielanzahl ab, nicht von der Anzahl verworfener Kandidaten.
    """
    start = time.monotonic()
    deadline = start + time_limit
    last_progress = start
    seen, xs, ys, ps, ss = set(), [], [], [], []
    attempted = 0
    duplicate_count = 0
    counts = {str(float(p)): 0 for p in densities}
    quota_values = [target_count // len(densities) + (i < target_count % len(densities))
                    for i in range(len(densities))]
    quotas = {str(float(p)): int(q) for p, q in zip(densities, quota_values)}
    retained = dict.fromkeys(quotas, 0)
    next_seeds = [0] * len(densities)
    cursor = 0
    reason = "time_limit"
    while len(xs) < target_count:
        boards, batch_p, batch_s = [], [], []
        planned = dict.fromkeys(quotas, 0)
        for offset in range(256):
            if time.monotonic() >= deadline:
                break
            # Nur Dichten mit freier Quote bearbeiten. Auch innerhalb eines
            # Batches keine Ueberfuellung; Seed-Stroeme laufen pro Dichte weiter.
            available = [i for i in range(len(densities))
                         if retained[str(float(densities[i]))] + planned[str(float(densities[i]))]
                         < quota_values[i]]
            if not available:
                break
            while cursor % len(densities) not in available:
                cursor += 1
            density_index = cursor % len(densities)
            cursor += 1
            probability = densities[density_index]
            sample_seed = next_seeds[density_index]
            next_seeds[density_index] += 1
            planned[str(float(probability))] += 1
            words = np.frombuffer(np.float64(probability).astype("<f8").tobytes(), dtype="<u4")
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(
                [seed, n, int(words[0]), int(words[1]), sample_seed])))
            boards.append((rng.random((n, n)) < probability).astype(np.uint8))
            batch_p.append(probability)
            batch_s.append(sample_seed)
        if not boards:
            break
        targets = step_batch(np.stack(boards), boundary)
        for x, y, probability, sample_seed in zip(targets, boards, batch_p, batch_s):
            if time.monotonic() >= deadline:
                break
            attempted += 1
            counts[str(float(probability))] += 1
            key = x.tobytes()
            if key in seen:
                duplicate_count += 1
                continue
            seen.add(key)
            xs.append(x.copy())
            ys.append(y)
            ps.append(probability)
            ss.append(sample_seed)
            retained[str(float(probability))] += 1
            if len(xs) == target_count:
                reason = "target_reached"
                break
        now = time.monotonic()
        if now - last_progress >= 5 or reason == "target_reached":
            print(f"{boundary.value}: {len(xs)}/{target_count} eindeutige Ziele, "
                  f"{attempted} Kandidaten geprueft, {now-start:.1f}s", flush=True)
            print("  Ausgangsdichten: " + ", ".join(
                f"{p}={retained[p]}/{quotas[p]}" for p in quotas), flush=True)
            last_progress = now
        if now >= deadline or reason == "target_reached":
            break
    shape = (-1, n, n)
    data = (np.asarray(xs, dtype=np.uint8).reshape(shape),
            np.asarray(ys, dtype=np.uint8).reshape(shape),
            np.asarray(ps, dtype=float), np.asarray(ss, dtype=np.int64))
    stats = {"samples": attempted, "unique_targets": len(xs),
             "duplicate_candidates": duplicate_count, "source_probability_counts": counts,
             "requested_unique_targets": target_count, "target_reached": len(xs) == target_count,
             "stop_reason": reason, "generation_seconds": time.monotonic() - start,
             "time_limit_seconds": time_limit,
             "quota_per_source_probability": quotas,
             "retained_per_source_probability": retained,
             "missing_per_source_probability": {p: quotas[p] - retained[p] for p in quotas}}
    return data, stats


def describe(X, y, probabilities, ids):
    # Exakte Population wird zusaetzlich gespeichert; Dichteklassen [0,.1), ... [.9,1].
    bins = np.minimum(9, 10 * X.sum(axis=(1, 2)) // (X.shape[1] * X.shape[2]))
    histogram = np.bincount(bins.astype(int), minlength=10)
    return {
        "samples": len(X), "unique_targets": len(set(ids)),
        "empty_targets": int(np.sum(X.sum(axis=(1, 2)) == 0)),
        "mean_target_density": float(X.mean()) if len(X) else None,
        "mean_predecessor_density": float(y.mean()) if len(y) else None,
        "source_probability_counts": {str(float(p)): int(np.sum(probabilities == p))
                                      for p in np.unique(probabilities)},
        "target_density_bin_edges": np.linspace(0, 1, 11).tolist(),
        "target_density_histogram": histogram.tolist(),
    }


def write_dataset(output, n, count=1000, densities=None, seed=42, split_seed=2026,
                  fractions=(0.8, 0.1, 0.1), condition="both",
                  target_count=None, time_limit=600):
    densities = list(densities if densities is not None else [i / 10 for i in range(1, 10)])
    fractions = tuple(fractions)
    if n < 3 or count < 1 or seed < 0 or split_seed < 0:
        raise ValueError("n >= 3, count >= 1 und nichtnegative Seeds erforderlich.")
    if not densities or any(not np.isfinite(p) or not 0 <= p <= 1 for p in densities):
        raise ValueError("Dichten muessen endlich und in [0,1] sein.")
    if len(set(densities)) != len(densities):
        raise ValueError("Dichten duerfen nicht doppelt vorkommen.")
    if len(fractions) != 3 or any(not np.isfinite(f) or f <= 0 for f in fractions) or not np.isclose(sum(fractions), 1, rtol=0, atol=1e-12):
        raise ValueError("Drei positive Split-Anteile mit Summe 1 erforderlich.")
    if condition not in (*BOUNDARIES, "both"):
        raise ValueError("Unbekannte Randbedingung.")
    if target_count is not None and (not isinstance(target_count, int) or target_count < 1):
        raise ValueError("target_count muss eine positive ganze Zahl sein.")
    if not np.isfinite(time_limit) or time_limit <= 0:
        raise ValueError("Zeitlimit muss endlich und positiv sein.")
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"{output} existiert bereits. Bitte einen neuen Ausgabeordner verwenden.")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=output.name + "_partial_", dir=output.parent))
    report = {"schema_version": 4, "n": n, "count_per_source_probability": count if target_count is None else None,
              "requested_unique_targets_per_boundary": target_count,
              "time_limit_seconds_per_boundary": time_limit if target_count is not None else None,
              "source_probabilities": densities, "generation_seed": seed,
              "split_seed": split_seed, "requested_split_fractions": dict(zip(SPLITS, fractions)),
              "numpy_version": np.__version__, "rng": "PCG64/SeedSequence",
              "forward_steps": 1, "burn_in": 0, "duplicates": "one sampled predecessor per exact target per boundary",
              "split_method": "unique targets stratified by target density and boundary membership",
              "conditions": {}, "warnings": []}
    try:
        datasets, generated_stats = {}, {}
        for name in (BOUNDARIES if condition == "both" else [condition]):
            if target_count is None:
                X, y, probabilities, seeds = generate(n, count, densities, seed, BOUNDARIES[name])
                original_ids = np.array([target_id(board) for board in X])
                generated_stats[name] = describe(X, y, probabilities, original_ids)
                X, y, probabilities, seeds = unique_targets(X, y, probabilities, seeds, seed)
            else:
                print(f"{name}: Suche {target_count} eindeutige Ziele, Limit {time_limit:g}s", flush=True)
                data, generated_stats[name] = generate_until_unique(
                    n, target_count, densities, seed, BOUNDARIES[name], time_limit)
                X, y, probabilities, seeds = data
                if not generated_stats[name]["target_reached"]:
                    report["warnings"].append(f"{name}: Zeitlimit erreicht; "
                        f"nur {len(X)}/{target_count} eindeutige Ziele gespeichert.")
                    missing = generated_stats[name]["missing_per_source_probability"]
                    report["warnings"].append(f"{name}: Fehlend je Ausgangsdichte: " +
                        ", ".join(f"{p}: {amount}" for p, amount in missing.items() if amount))
            ids = np.array([target_id(board) for board in X])
            datasets[name] = X, y, probabilities, seeds, ids
        split_map = assign_splits(datasets, split_seed, fractions)
        for name, (X, y, probabilities, seeds, ids) in datasets.items():
            boundary = BOUNDARIES[name]
            assignments = np.array([split_map[h] for h in ids], dtype=int)
            folder = staging / name
            folder.mkdir()
            summary = {"generated": generated_stats[name],
                       "duplicates_removed": generated_stats[name]["samples"] - len(X),
                       "total": describe(X, y, probabilities, ids), "splits": {}}
            for index, split in enumerate(SPLITS):
                mask = assignments == index
                sx, sy = X[mask], y[mask]
                # Feste Integritaetspruefung fuer ALLE gespeicherten Paare.
                if len(sy) and not np.array_equal(step_batch(sy, boundary), sx):
                    raise RuntimeError("Forward-Pruefung fehlgeschlagen.")
                np.savez_compressed(folder / f"{split}.npz", X=sx, y=sy,
                    boundary=boundary.value, task="reverse", n=n,
                    source_probability=probabilities[mask], sample_seed=seeds[mask],
                    generation_seed=seed, split_seed=split_seed, target_id=ids[mask],
                    predecessor_density=sy.mean(axis=(1, 2)), target_density=sx.mean(axis=(1, 2)),
                    target_population=sx.sum(axis=(1, 2)), split=split)
                info = describe(sx, sy, probabilities[mask], ids[mask])
                info["sample_fraction"] = len(sx) / len(X) if len(X) else 0.0
                summary["splits"][split] = info
                if not len(sx) or abs(info["sample_fraction"] - fractions[index]) > 0.05:
                    report["warnings"].append(f"{name}/{split}: {len(sx)}/{len(X)} Paare. "
                        "Zu wenige Ziele in einzelnen Dichteklassen; Rundung kann die Anteile verschieben.")
            # Disjunkte Zielmengen: auch mehrere Vorgaenger desselben Ziels bleiben zusammen.
            groups = [set(ids[assignments == i]) for i in range(3)]
            if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
                raise RuntimeError("Ziel-Leakage zwischen Splits.")
            report["conditions"][name] = summary
            if len(set(ids)) != len(ids):
                raise RuntimeError("Doppelte Ziele nach Deduplizierung.")
            print(f"{name}: erzeugt={generated_stats[name]['samples']}, "
                  f"eindeutig={len(X)}, entfernt={summary['duplicates_removed']}", flush=True)
            print(f"{name}: " + ", ".join(f"{s}={summary['splits'][s]['samples']}" for s in SPLITS), flush=True)
        (staging / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        # Ziel existiert absichtlich nicht: keine alten Ergebnisse ueberschreiben.
        staging.rename(output)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    for warning in report["warnings"]:
        print("Hinweis:", warning)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=5)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--count", type=int, help="Alter Modus: feste Kandidatenzahl pro Dichte/Rand")
    mode.add_argument("--target-count", type=int, help="Gesamtquote pro Rand, auf Dichten verteilt (Standard: 45000)")
    mode.add_argument("--target-per-density", type=int, help="Eindeutige Ziele pro Ausgangsdichte und Rand")
    parser.add_argument("--time-limit", type=float, default=600, help="Sekunden fuer Suche PRO Rand (Standard: 600)")
    parser.add_argument("--densities", type=float, nargs="+", default=[i / 10 for i in range(1, 10)])
    parser.add_argument("--seed", type=int, default=42, help="Seed der Datengenerierung")
    parser.add_argument("--split-seed", type=int, default=2026, help="Seed der Zielgruppen-Aufteilung")
    parser.add_argument("--splits", type=float, nargs=3, default=(0.8, 0.1, 0.1), metavar=("TRAIN", "VAL", "TEST"))
    parser.add_argument("--condition", choices=["both", *BOUNDARIES], default="both")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    try:
        if args.target_per_density is not None:
            if args.target_per_density < 1:
                raise ValueError("--target-per-density muss positiv sein.")
            target_count = args.target_per_density * len(args.densities)
        else:
            target_count = (args.target_count if args.target_count is not None else 45000) if args.count is None else None
        suffix = f"_quota{target_count}" if target_count is not None else ""
        output = args.output_dir or Path(f"data_reverse_unique_N{args.n}{suffix}")
        write_dataset(output, args.n, args.count if args.count is not None else 1000,
                      args.densities, args.seed, args.split_seed, args.splits, args.condition,
                      target_count=target_count, time_limit=args.time_limit)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    print(f"Fertig: {output.resolve()} (Daten und summary.json)")


if __name__ == "__main__":
    main()
