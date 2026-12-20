"""Frozen Leaky-ReLU checkpoints, one prediction and two bounded repairs per HSLU case."""
from pathlib import Path
import argparse
import hashlib
import json
import multiprocessing as mp
import time
import numpy as np
from gol.core import Boundary, step
from run_hslu_cases import target_board, scalar_forward, GLYPHS

ROOT = Path(__file__).resolve().parent


def repair_worker(target, candidate, condition, with_sat, pipe):
    from gol.cell_repair import repair
    try:
        boundary = Boundary.WRAP if condition == 'torus' else Boundary.FIXED_ONES
        result = repair(target, candidate, boundary, with_sat=with_sat, global_fallback=False)
        board = np.asarray(result['predecessor'], dtype=np.uint8)
        forward = scalar_forward(board, boundary)
        np.testing.assert_array_equal(forward, step(board, boundary))
        assert int(np.count_nonzero(forward != target)) == result['wrong_after']
        result['forward'] = forward.tolist()
        pipe.send(result)
    except Exception as exc:
        pipe.send({'status': 'ERROR', 'error': repr(exc)})
    finally:
        pipe.close()


def main():
    import torch
    from gol.cnn import ReverseCNN, probabilities
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-size', type=int, default=20, choices=[5, 10, 15, 20])
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir
    if out.exists() and any(out.iterdir()):
        raise FileExistsError('Use a new empty result folder')
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    manifest = dict(model_size=args.model_size, gaps=[2, 1], margin=1, glyphs=GLYPHS,
                    attempts_per_case=1, threshold=.5, max_flips=32, radii=[1, 2, 3],
                    max_free_fraction=.5, local_conflicts=100, local_solver='glucose3',
                    timeout_seconds=60, global_fallback=False, retrained=False,
                    conditions=['torus', 'fixed_live'], checkpoints={}, code_sha256={})
    for file in [Path(__file__), ROOT/'gol/cnn.py', ROOT/'gol/cell_repair.py',
                 ROOT/'gol/local_repair_v2.py', ROOT/'gol/restricted_encoding.py',
                 ROOT/'gol/rect_grid.py', ROOT/'gol/local_repair.py', ROOT/'run_hslu_cases.py']:
        manifest['code_sha256'][file.name] = hashlib.sha256(file.read_bytes()).hexdigest()
    for condition in manifest['conditions']:
        path = ROOT/f'auswertungen/cnn/results_cnn_leaky_seed42/N{args.model_size}/{condition}/best.pt'
        manifest['checkpoints'][condition] = dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (out/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
    ctx = mp.get_context('spawn')
    for condition in manifest['conditions']:
        checkpoint = torch.load(manifest['checkpoints'][condition]['path'], map_location='cpu', weights_only=True)
        cfg = checkpoint['config']
        assert cfg['activation'] == 'leaky_relu' and cfg['condition'] == condition
        model = ReverseCNN(condition, cfg['width'], cfg['depth'], use_mask=cfg['use_mask'],
                           activation=cfg['activation'], negative_slope=cfg['negative_slope'])
        model.load_state_dict(checkpoint['state_dict'])
        # Warm-up on zeros, outside measurement, without a HSLU search.
        probabilities(model, np.zeros((1, 7, 20), np.uint8))
        boundary = Boundary.WRAP if condition == 'torus' else Boundary.FIXED_ONES
        for gap in manifest['gaps']:
            target = target_board(gap)
            start = time.perf_counter()
            proba = probabilities(model, target[None])[0]
            candidate = (proba >= .5).astype(np.uint8)
            forward = step(candidate, boundary)
            inference = time.perf_counter() - start
            result = dict(gap=gap, condition=condition, shape=list(target.shape), model_size=args.model_size,
                          target=target.tolist(), probabilities=proba.tolist(), candidate=candidate.tolist(),
                          cnn_wrong=int(np.count_nonzero(forward != target)), inference_seconds=inference,
                          repairs={})
            for strategy in ('greedy', 'greedy_local'):
                parent, child = ctx.Pipe(False)
                process = ctx.Process(target=repair_worker, args=(target, candidate, condition, strategy == 'greedy_local', child))
                start = time.perf_counter()
                process.start()
                child.close()
                if parent.poll(60):
                    try:
                        repair = parent.recv()
                    except EOFError:
                        repair = dict(status='ERROR', error='Worker exited without result')
                else:
                    repair = dict(status='TIMEOUT')
                process.join(.5)
                if process.is_alive():
                    process.terminate()
                process.join()
                parent.close()
                repair['wall_seconds'] = time.perf_counter() - start
                result['repairs'][strategy] = repair
                print(args.model_size, gap, condition, strategy, 'CNN wrong', result['cnn_wrong'],
                      'remaining', repair.get('wrong_after'), repair['status'], flush=True)
            (out/f'gap{gap}_{condition}.json').write_text(json.dumps(result, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
