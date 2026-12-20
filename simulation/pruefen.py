"""Prüft die veröffentlichten Ergebnisse ohne Training und ohne neue SAT-Suche."""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from gol.core import Boundary, step_batch

SIM = Path(__file__).resolve().parent
ROOT = SIM.parent
RESULTS = SIM / "auswertungen"
CNN = RESULTS / "cnn"
C = CNN / "single_C_32396_seed42"
RUN = CNN / "laufzeit_C_19122026"
BORDERS = {"torus": Boundary.WRAP, "fixed_live": Boundary.FIXED_ONES}


def require(ok, label):
    if not ok:
        raise ValueError(label)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def errors(boards, targets, border):
    return np.sum(step_batch(np.asarray(boards, dtype=np.uint8), BORDERS[border])
                  != targets, axis=(1, 2))


def check_export():
    models = ROOT / "Prototyp" / "modelle"
    entries = (models / "Herkunft.txt").read_text(encoding="utf-8-sig").splitlines()
    require(len(entries) == 8, "Anzahl der Modelle im Prototyp")
    for line in entries:
        name, source, expected = line.split()
        require((models / name).is_file(), name)
        require(digest(SIM / source.replace("\\", "/")) == expected, source)
    print("Modellherkunft: 8 PyTorch-Prüfsummen stimmen mit Herkunft.txt überein.")


def check_benchmarks():
    result = read(RUN / "auswertung.json")
    valid = np.zeros(3, dtype=int)
    wrong = np.zeros(3, dtype=int)
    total = cells = 0
    ids = set()
    for n in (5, 10, 15, 20):
        for border in BORDERS:
            rel = Path(f"N{n}") / border
            group = C / rel
            cfg = read(group / "config.json")
            for split in ("train", "test", "validation"):
                path = SIM / "data_cnn_C_32396" / rel / f"{split}.npz"
                require(digest(path) == cfg["sources"][split], str(path))
                if split != "train":
                    require(digest(SIM / "data_cnn_equal" / rel / path.name)
                            == cfg["sources"][split], f"Unterschiedliche Daten: {rel}/{split}")
            with (np.load(SIM / "data_cnn_equal" / rel / "test.npz") as data,
                  np.load(group / f"N{n}.npz") as pred,
                  np.load(group / f"N{n}_repairs.npz") as rep):
                target = data["X"]
                np.testing.assert_array_equal(target, pred["X"])
                for obj in (pred, rep):
                    np.testing.assert_array_equal(obj["target_id"], data["target_id"])
                ids.update((n, border, str(i)) for i in data["target_id"])
                require(not errors(data["y"], target, border).any(), f"Testziele {rel}")
                candidates = (pred["predecessor"], rep["greedy"], rep["local"])
                e = np.stack([errors(b, target, border) for b in candidates])
                np.testing.assert_array_equal(e, rep["wrong"])
                valid += np.sum(e == 0, axis=1)
                wrong += e.sum(axis=1)
                total += len(target)
                cells += target.size
    require(len(ids) == total == 25020, "Anzahl eindeutiger Testfälle")
    for index, label in enumerate(("CNN", "Zellkorrektur", "Lokale SAT-Reparatur")):
        row = result["all"][str((0, index))]
        require(row[0] == valid[index], label)
        acc = 100 * (1 - wrong[index] / cells)
        require(abs(row[2] - acc) <= 0.000051, label + " Zellgenauigkeit")
        print(f"{label}: {valid[index]}/{total} gültig, {acc:.2f} % richtige Zielzellen.")
    sat_path = RESULTS / "sat/results_sat_measurements_w10/measurements.csv"
    with sat_path.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    sat = {(int(row["n"]), row["condition"], row["target_id"]): row["status"]
           for row in rows}
    require(len(rows) == total and set(sat) == ids, "SAT-Testfälle")
    counts = Counter(sat.values())
    require(counts == {"SAT": 24952, "TIMEOUT": 67, "ERROR": 1}, "SAT-Status")
    require(result["all"]["(0, 3)"][0] == counts["SAT"], "SAT-Vergleich")
    print(f"Globale SAT-Suche: {counts['SAT']}/{total} gültig, "
          f"{counts['TIMEOUT']} Zeitüberschreitungen, {counts['ERROR']} technischer Abbruch.")
    return sat


def check_sat(sat):
    # Direkt aus dem ZIP lesen. Der Test benötigt keine entpackten Einzelfälle.
    todo = sat.copy()
    for n in (5, 10, 15, 20):
        with ZipFile(ROOT / f"Rohdaten/sat_N{n}.zip") as archive:
            for name in archive.namelist():
                row = json.loads(archive.read(name))
                b = row["condition"]
                key = row["n"], b, row["target_id"]
                require(todo.pop(key) == row["status"], name)
                if row["status"] == "SAT":
                    require(not errors([row["predecessor"]], np.array([row["target"]]), b)[0], name)
    require(not todo, "Fehlende SAT-Fälle")
    print("Alle gespeicherten SAT-Treffer ergeben nach einem Schritt das jeweilige Ziel.")


def check_hslu():
    cases = read(C / "hslu_randabstand/faelle.json")
    seen = set()
    hits = np.zeros(3, dtype=int)
    controls = np.zeros(3, dtype=int)
    for case in cases:
        border = case["condition"]
        target = np.asarray(case["target"])
        h, w = target.shape
        seen.add((border, h, w))
        repair = case["repair"]
        boards = [case["cnn"], repair.get("pre_sat_candidate", case["cnn"]),
                  repair["predecessor"]]
        e = errors(boards, target, border)
        np.testing.assert_array_equal(e, case["wrong"])
        hits += e == 0
        with np.load(C / f"dichte_C/{border}_{h}x{w}.npz") as z:
            x = z["X"]
            require(len(x) == 100 and np.all(x.sum((1, 2)) == 40), "Kontrollgruppe")
            require(not errors(z["source"], x, border).any(), "Erreichbarkeit der Kontrollen")
            require(not np.all(x == target, axis=(1, 2)).any(), "Schriftzug in Kontrollgruppe")
            e = np.stack([errors(z[stage], x, border) for stage in ("cnn", "greedy", "local")])
            np.testing.assert_array_equal(e, z["wrong"])
            controls += (e == 0).sum(1)
    require(len(cases) == len(seen) == 16, "HSLU-Fallzahl")
    np.testing.assert_array_equal(hits, [2, 3, 13])
    np.testing.assert_array_equal(controls, [156, 270, 974])
    print("HSLU (16 Ziele):", *hits, " / Kontrollen (1’600 Ziele):", *controls)


def check_reference():
    for name, count, key in (("results_density", 180, "solutions_equal"),
                             ("results_density_classification", 1800, "class_equal")):
        report = read(RESULTS / name / "analyse/comparison.json")
        rows = report["cases"]
        require(len(rows) == count and not report["invalid_files"]
                and all(r[key] and r["status"] == "match" for r in rows), name)
    print("5×5-Vergleichsprotokolle: 180 gleiche Lösungsmengen und 1’800 gleiche Klassen.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sat", action="store_true", help="Auch SAT-Treffer aus den ZIP-Dateien nachrechnen")
    args = parser.parse_args()
    check_export()
    check_reference()
    sat = check_benchmarks()
    check_hslu()
    if args.sat:
        check_sat(sat)
    print("Prüfung abgeschlossen.")


if __name__ == "__main__":
    main()
