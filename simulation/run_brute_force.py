"""Startpunkt: Run-Taste nutzt CONFIG; Argumente ueberschreiben diese Werte."""
import argparse
from pathlib import Path

from gol.brute_force import load_target, run_experiment

CONFIG = {
    "n": 4,
    "seed": 42,
    "use_manual_target": False,
    "manual_target": [[0, 1, 0, 0], [1, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0]],
    "target_name": "mein_ziel",
    "force_zero_corners": False,
    "max_runtime_seconds": None,
    "progress_interval_seconds": 1.0,
    "output_dir": str(Path(__file__).resolve().parent / "auswertungen/bruteforce/results"),
}


def main():
    p = argparse.ArgumentParser(description="Brute Force: gleiches Ziel unter Torus und Fixed-Live")
    p.add_argument("--n", type=int, default=CONFIG['n'])
    p.add_argument("--seed", type=int, default=CONFIG['seed'])
    p.add_argument("--manual-target", type=Path, help="JSON-Matrix oder TXT, ersetzt CONFIG-Matrix")
    p.add_argument("--use-manual-target", action=argparse.BooleanOptionalAction,
                   default=CONFIG['use_manual_target'])
    p.add_argument("--target-name", default=CONFIG['target_name'])
    p.add_argument("--force-zero-corners", action=argparse.BooleanOptionalAction,
                   default=CONFIG['force_zero_corners'])
    p.add_argument("--max-runtime-seconds", type=float, default=CONFIG['max_runtime_seconds'])
    p.add_argument("--progress-interval-seconds", type=float, default=CONFIG['progress_interval_seconds'])
    p.add_argument("--output-dir", type=Path, default=CONFIG['output_dir'])
    p.add_argument("--fixed-live-first", action="store_true", help="Reihenfolge zur Kontrolle umkehren")
    p.add_argument("--quiet", action="store_true")
    args = p.parse_args()
    if args.n > 5 and args.max_runtime_seconds is None:
        p.error("Fuer N > 5 ein explizites Zeitlimit setzen; vollstaendige Suche ist unpraktisch.")
    try:
        manual = (load_target(args.manual_target) if args.manual_target else
                  CONFIG['manual_target'] if args.use_manual_target else None)
        run_experiment(n=args.n, seed=args.seed, manual_target=manual,
                       target_name=args.target_name, force_zero_corners=args.force_zero_corners,
                       max_runtime_seconds=args.max_runtime_seconds,
                       progress_interval_seconds=args.progress_interval_seconds,
                       output_dir=args.output_dir, quiet=args.quiet,
                       boundary_order=("fixed_live", "torus") if args.fixed_live_first else
                                      ("torus", "fixed_live"))
    except (ValueError, OSError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
