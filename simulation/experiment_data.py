"""Gemeinsames Einlesen der bestehenden Reverse-Life-NPZ-Dateien."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np
from gol.core import Boundary, step_batch

CONDITIONS = {'torus': Boundary.WRAP, 'fixed_live': Boundary.FIXED_ONES}


def board_id(board):
    shape = np.asarray(board.shape, dtype='<u4').tobytes()
    return hashlib.sha256(shape + np.asarray(board, dtype=np.uint8).tobytes()).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, obj):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def density_bins(X):
    return np.minimum(9, 10 * X.sum(axis=(1, 2)) // (X.shape[1] * X.shape[2])).astype(int)


def stratified_indices(X, count, seed):
    """Proportionale Auswahl ohne Zuruecklegen; Zieldichten in Zehntelklassen."""
    if not 0 < count <= len(X):
        raise ValueError(f'Auswahl {count} muss zwischen 1 und {len(X)} liegen.')
    bins = density_bins(X)
    sizes = np.bincount(bins, minlength=10)
    expected = sizes * (count / len(X))
    quotas = np.floor(expected).astype(int)
    remaining = count - int(quotas.sum())
    order = np.argsort(-(expected - quotas), kind='stable')
    quotas[order[:remaining]] += 1
    rng = np.random.Generator(np.random.PCG64(seed))
    indices = np.concatenate([rng.permutation(np.flatnonzero(bins == b))[:q]
                              for b, q in enumerate(quotas)])
    return rng.permutation(indices)


def discover(inputs, expected_sizes=(5, 10, 15, 20), require_all=True):
    """Explizite vier Groessenordner; alternativ der Ordner mit deren Kindern.

    Keine rekursive Suche durch beliebige Ergebnis-/Backupordner. Mehrere
    Versionen derselben Groesse werden als Mehrdeutigkeit abgelehnt.
    """
    roots = []
    for value in inputs:
        path = Path(value).resolve()
        if not path.is_dir():
            raise ValueError(f'Datenordner fehlt: {path}')
        if any((path / name / 'train.npz').is_file() for name in CONDITIONS):
            roots.append(path)
        else:
            roots.extend(child for child in sorted(path.iterdir()) if child.is_dir() and
                         any((child / name / 'train.npz').is_file() for name in CONDITIONS))
    found = {}
    for root in dict.fromkeys(roots):
        for name in CONDITIONS:
            train = root / name / 'train.npz'
            if not train.is_file():
                if require_all:
                    raise ValueError(f'Randbedingung fehlt: {root / name}')
                continue
            with np.load(train, allow_pickle=False) as data:
                if 'X' not in data or data['X'].ndim != 3:
                    raise ValueError(f'Ungueltiges X: {train}')
                n = data['X'].shape[1]
                if data['X'].shape[2] != n:
                    raise ValueError(f'Grid nicht quadratisch: {train}')
            if n not in expected_sizes:
                continue
            key = (n, name)
            if key in found:
                raise ValueError(f'Mehrere Datenversionen fuer N={n}/{name}. Bitte --input explizit angeben.')
            found[key] = root / name
    if not found:
        raise ValueError('Keine passenden Datensaetze gefunden.')
    if require_all:
        missing = [(n, name) for n in expected_sizes for name in CONDITIONS if (n, name) not in found]
        if missing:
            raise ValueError(f'Fehlende Kombinationen: {missing}')
    return dict(sorted(found.items()))


def load_split(path, condition, expected_n=None, expected_split=None):
    """Binaerwerte vor Umwandlung pruefen, IDs neu berechnen, Labels vorwaerts pruefen."""
    path = Path(path)
    try:
        with np.load(path, allow_pickle=False) as archive:
            payload = {key: archive[key] for key in archive.files}
    except (EOFError, OSError, ValueError) as exc:
        raise ValueError(f'NPZ-Datei nicht lesbar: {path}: {exc}') from exc
    if 'X' not in payload or 'y' not in payload:
        raise ValueError(f'X/y fehlen: {path}')
    X, y = payload['X'], payload['y']
    if X.ndim != 3 or y.shape != X.shape or X.shape[1] != X.shape[2] or X.shape[1] < 3:
        raise ValueError(f'Ungueltige Boardformen: {path}')
    if expected_n is not None and X.shape[1] != expected_n:
        raise ValueError(f'Falsche Gridgroesse: {path}')
    for array in (X, y):
        if not np.all((array == 0) | (array == 1)):
            raise ValueError(f'Nichtbinaere Zellen: {path}')
    if str(payload.get('task', '')) != 'reverse':
        raise ValueError(f'Kein reverse-Datensatz: {path}')
    if str(payload.get('boundary', '')) != CONDITIONS[condition].value:
        raise ValueError(f'Rand-Metadaten stimmen nicht mit {condition} ueberein: {path}')
    if expected_split and 'split' in payload and str(payload['split']) != expected_split:
        raise ValueError(f'Split-Metadaten stimmen nicht: {path}')
    ids = np.array([board_id(board) for board in X], dtype='<U64')
    if len(set(ids)) != len(ids):
        raise ValueError(f'Doppelte Ziele in {path}. Bitte eindeutige Datensatzversion benutzen.')
    if 'target_id' in payload and not np.array_equal(payload['target_id'], ids):
        raise ValueError(f'Gespeicherte Ziel-IDs stimmen nicht: {path}')
    for start in range(0, len(y), 512):
        if not np.array_equal(step_batch(y[start:start+512], CONDITIONS[condition]), X[start:start+512]):
            raise ValueError(f'Ungueltige bekannte Vorgaenger: {path}, Batch ab {start}')
    payload['X'], payload['y'] = X.astype(np.uint8), y.astype(np.uint8)
    payload['target_id'] = ids
    payload['target_density'] = X.mean(axis=(1, 2))
    return payload


def describe(payload):
    X = payload['X']
    return {'samples': len(X), 'unique_targets': len(set(payload['target_id'])),
            'target_density_counts': np.bincount(density_bins(X), minlength=10).tolist(),
            'mean_target_density': float(X.mean()) if len(X) else None}
