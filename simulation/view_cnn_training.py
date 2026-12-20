"""Trainingsanzeige: live, Wiederholung oder PNG-Export ohne laufendes Training."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.colors import ListedColormap
from matplotlib.ticker import MaxNLocator
from gol.core import step_batch
from experiment_data import CONDITIONS


def read_frame(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def render_frame(frame, example=0, figure=None):
    """Dieselbe Darstellung fuer GUI und praesentationsfaehigen Export."""
    fig = figure if figure is not None else Figure(figsize=(15.5, 8.5), dpi=110)
    fig.clear()
    fig.set_facecolor('#ffffff')
    grid = fig.add_gridspec(2, 15, left=.055, right=.97, bottom=.12,
                           top=.87, hspace=.62, wspace=1.5, height_ratios=[1, 1.12])
    history = frame['history']
    epoch = [r['epoch'] for r in history]
    name = 'Torus' if frame['condition'] == 'torus' else 'Fixed-Live'
    fig.suptitle(f'Reverse Game of Life  |  {frame["n"]}×{frame["n"]} · {name} · Epoche {frame["epoch"]}',
                 fontsize=20, x=.055, ha='left', y=.975)
    fig.text(.055, .912, 'Validation: unbekannte Zielboards · feste Beispiele über alle Epochen · Schwelle 0.5',
             fontsize=11, color='#475569')
    axes = [fig.add_subplot(grid[0, i*5:(i+1)*5]) for i in range(3)]
    axes[0].plot(epoch, [r['train_loss'] for r in history], label='Training', color='#2563eb')
    axes[0].plot(epoch, [r['validation_loss'] for r in history], label='Validation', color='#d97706', linestyle='--')
    is_rule = history[-1].get('objective') == 'rule'
    axes[0].set(title='Lernfehler anhand der Life-Regel' if is_rule else 'Lernfehler am gespeicherten Vorgänger',
                ylabel='Forward-BCE + Binärstrafe' if is_rule else 'Binäre Kreuzentropie (BCE)')
    axes[0].legend(frameon=False, fontsize=9)
    axes[1].plot(epoch, [100*r['validity'] for r in history], color='#0f766e', marker='o', markersize=3)
    axes[1].set(title='Vollständig gültige Boards', ylabel='Anteil der Validation (%)', ylim=(-2, 102))
    axes[2].plot(epoch, [r['mean_wrong_target_cells'] for r in history], color='#9333ea')
    axes[2].set(title='Fehler nach dem Vorwärtsschritt', ylabel='Falsche Zielzellen pro Board', ylim=(0, None))
    for ax in axes:
        ax.set_xlabel('Epoche')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
        ax.set_xlim(.5, max(1.5, frame['epoch'] + .5))
        ax.grid(alpha=.18)
        ax.spines[['top', 'right']].set_visible(False)
        ax.axvline(frame['best_epoch'], color='#64748b', alpha=.45, linewidth=1)
        ax.tick_params(labelsize=9)
    entry = frame['examples'][example]
    target = np.asarray(entry['target'], dtype=np.uint8)
    p = np.asarray(entry['probabilities'])
    pred = (p >= .5).astype(np.uint8)
    forward = step_batch(pred[None], CONDITIONS[frame['condition']])[0]
    mismatch = forward != target
    wrong = int(mismatch.sum())
    binary = ListedColormap(['#f1f5f9', '#1e293b'])
    error_cmap = ListedColormap(['#f1f5f9', '#dc2626'])
    boards = [target, p, pred, forward, mismatch]
    titles = ['1  Zielboard', '2  CNN-Wahrscheinlichkeit', '3  Vorgänger ab 0.5',
              '4  Ein Life-Schritt', '5  Abweichung zum Ziel']
    for i, (board, title) in enumerate(zip(boards, titles)):
        ax = fig.add_subplot(grid[1, i*3:(i+1)*3])
        im = ax.imshow(board, cmap='viridis' if i == 1 else error_cmap if i == 4 else binary,
                       vmin=0, vmax=1, interpolation='nearest')
        ax.set_title(title, fontsize=11, pad=12)
        ax.set_xticks(np.arange(-.5, len(board), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(board), 1), minor=True)
        ax.grid(which='minor', color='#cbd5e1', linewidth=.45)
        ax.tick_params(which='both', bottom=False, left=False, labelbottom=False, labelleft=False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        if i == 1:
            bar = fig.colorbar(im, ax=ax, orientation='horizontal', fraction=.07, pad=.04, ticks=[0, .5, 1])
            bar.ax.tick_params(labelsize=9)
        if i == 4:
            ax.set_xlabel('Gültiger Vorgänger' if wrong == 0 else f'{wrong} falsche Zielzellen',
                          fontsize=11, color='#0f766e' if wrong == 0 else '#b91c1c', labelpad=9)
    fig.text(.055, .055, f'Beispiel {example+1} · Zieldichte {target.mean():.2f} · ID {entry["target_id"][:12]}  |  '
             f'Bestes Modell bisher: Epoche {frame["best_epoch"]}', fontsize=10, color='#475569')
    fig.text(.055, .025, ('Training: differenzierbarer Life-Schritt + Binärstrafe. Bewertung: exakter binärer Life-Schritt.'
                         if is_rule else 'BCE trainiert gegen einen bekannten Vorgänger. Gültigkeit prüft die Life-Regel und erlaubt andere Vorgänger.'),
             fontsize=10, color='#475569')
    return fig


class TrainingWindow:
    def __init__(self, root, folder):
        import tkinter as tk
        from tkinter import ttk
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        self.root, self.folder = root, Path(folder)
        self.paths, self.position, self.example = [], 0, 0
        self.live, self.playing, self.last_drawn = True, False, None
        root.title('Reverse Game of Life — Training')
        root.geometry('1400x900')
        self.status = tk.StringVar(value='Warte auf die erste Epoche …')
        ttk.Label(root, textvariable=self.status, padding=8).pack(fill='x')
        self.progress = ttk.Progressbar(root, maximum=100)
        self.progress.pack(fill='x', padx=8)
        controls = ttk.Frame(root, padding=8)
        controls.pack(fill='x')
        ttk.Button(controls, text='◀ Epoche', command=lambda: self.move(-1)).pack(side='left')
        ttk.Button(controls, text='Epoche ▶', command=lambda: self.move(1)).pack(side='left', padx=4)
        self.play_button = ttk.Button(controls, text='Wiedergabe', command=self.play)
        self.play_button.pack(side='left', padx=4)
        ttk.Button(controls, text='Live folgen', command=self.follow).pack(side='left', padx=4)
        ttk.Label(controls, text='Validation-Beispiel:').pack(side='left', padx=(20, 5))
        self.choice = ttk.Combobox(controls, values=['A · niedrige Dichte', 'B · mittlere Dichte',
                                                  'C · hohe Dichte'], state='readonly', width=22)
        self.choice.current(1)
        self.example = 1
        self.choice.pack(side='left')
        self.choice.bind('<<ComboboxSelected>>', self.choose)
        ttk.Button(controls, text='PNG speichern', command=self.export).pack(side='right')
        self.figure = Figure(figsize=(15.5, 8.5), dpi=100)
        self.figure.text(.5, .5, 'Die Kurven und Boards erscheinen nach der ersten Validation.', ha='center')
        self.canvas = FigureCanvasTkAgg(self.figure, master=root)
        self.canvas.get_tk_widget().pack(fill='both', expand=True)
        self.tick()

    def move(self, delta):
        self.live, self.playing = False, False
        self.play_button.configure(text='Wiedergabe')
        self.position = max(0, min(len(self.paths)-1, self.position+delta))
        self.draw()

    def play(self):
        self.live = False
        self.playing = not self.playing
        if self.playing and self.position >= len(self.paths)-1:
            self.position = 0
        self.play_button.configure(text='Pause' if self.playing else 'Wiedergabe')
        self.draw()

    def follow(self):
        self.live, self.playing = True, False
        self.play_button.configure(text='Wiedergabe')
        if self.paths:
            self.position = len(self.paths)-1
            self.draw()

    def choose(self, event=None):
        self.example = self.choice.current()
        self.draw()

    def draw(self):
        if not self.paths:
            return
        self.position = max(0, min(self.position, len(self.paths)-1))
        frame = read_frame(self.paths[self.position])
        example = min(self.example, len(frame['examples'])-1)
        render_frame(frame, example, self.figure)
        self.last_drawn = (str(self.paths[self.position]), example)
        self.canvas.draw_idle()

    def export(self):
        if not self.paths:
            return
        from tkinter import filedialog
        filename = filedialog.asksaveasfilename(defaultextension='.png',
                    initialfile=f'training_epoche_{self.position+1:04d}.png',
                    filetypes=[('PNG-Abbildung', '*.png')])
        if filename:
            self.figure.savefig(filename, dpi=180, facecolor='white')

    def tick(self):
        self.paths = sorted((self.folder / 'visuals').glob('epoch_*.json'))
        try:
            state = read_frame(self.folder / 'progress.json')
            status = {'initializing': 'Vorbereitung', 'training': 'Training',
                      'validation': 'Validation', 'complete': 'Abgeschlossen',
                      'interrupted': 'Unterbrochen', 'failed': 'Fehler'}.get(state['status'], state['status'])
            shown = self.position+1 if self.paths else '–'
            self.status.set(f'{status} · Epoche {state.get("epoch", "–")} / {state.get("epochs", "–")} · '
                            f'Trainingsbatch {state.get("batch", "–")} / {state.get("batches", "–")} · '
                            f'Anzeige: Epoche {shown} · {"Live" if self.live else "Aufzeichnung"}')
            self.progress['value'] = 100*state.get('batch', 0)/max(1, state.get('batches', 1))
            if state['status'] == 'complete':
                self.progress['value'] = 100
        except (OSError, ValueError, KeyError):
            self.status.set('Warte auf Trainingsdaten …')
        if self.paths:
            if self.live:
                self.position = len(self.paths)-1
            elif self.playing:
                self.position = min(self.position+1, len(self.paths)-1)
                if self.position == len(self.paths)-1:
                    self.playing = False
                    self.play_button.configure(text='Wiedergabe')
            key = (str(self.paths[self.position]), min(self.example, len(read_frame(self.paths[self.position])['examples'])-1))
            if key != self.last_drawn:
                self.draw()
        self.root.after(1200, self.tick)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', help='Ergebnisordner eines Modells, z.B. auswertungen/cnn/results_cnn_seed42/N5/torus')
    parser.add_argument('--export', help='Letzte aufgezeichnete Epoche als PNG speichern, ohne Fenster')
    parser.add_argument('--example', type=int, choices=[1, 2, 3], default=2)
    args = parser.parse_args()
    if args.export:
        paths = sorted((Path(args.folder) / 'visuals').glob('epoch_*.json'))
        if not paths:
            parser.error('Keine aufgezeichneten Epochen gefunden. Neues Training mit aktueller Version starten.')
        frame = read_frame(paths[-1])
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        fig = render_frame(frame, min(args.example-1, len(frame['examples'])-1))
        FigureCanvasAgg(fig)
        fig.savefig(args.export, dpi=160, facecolor='white')
    else:
        import tkinter as tk
        root = tk.Tk()
        window = TrainingWindow(root, args.folder)
        root.mainloop()


if __name__ == '__main__':
    main()
