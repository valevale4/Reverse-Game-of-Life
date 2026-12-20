"""Kleine, atomar gespeicherte Trainingsaufzeichnungen ohne GUI-Abhaengigkeit."""
from pathlib import Path
import numpy as np
from experiment_data import save_json


def write_progress(output, **values):
    save_json(Path(output) / 'progress.json', values)


def record_epoch(output, validation, probabilities, history, n, condition, best_epoch):
    # Feste Beispiele aus niedriger, mittlerer und hoher Zieldichte.
    # Keine Auswahl anhand des Erfolgs; nur Validation, niemals Test.
    order = np.argsort(validation['X'].mean(axis=(1, 2)), kind='stable')
    indices = order[np.rint(np.linspace(0, len(order)-1, min(3, len(order)))).astype(int)]
    frame = {'n': n, 'condition': condition, 'epoch': history[-1]['epoch'],
             'best_epoch': best_epoch, 'history': history,
             'examples': [{'index': int(i), 'target_id': str(validation['target_id'][i]),
                           'target': validation['X'][i].tolist(),
                           'probabilities': probabilities[i].tolist()}
                          for i in indices]}
    frames = Path(output) / 'visuals'
    frames.mkdir(exist_ok=True)
    save_json(frames / f'epoch_{frame["epoch"]:04d}.json', frame)
    return frame
