import json
from pathlib import Path
import signal
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from gol.core import Boundary, GameOfLife, neighbor_counts, step, step_batch
from gol.brute_force import candidate_board, make_target, run_experiment, search


class ForwardTests(unittest.TestCase):
    def test_local_rule_all_512_combinations(self):
        # Ein Testorakel mit expliziter Fallentscheidung; kein zweiter Simulator.
        for i in range(512):
            board = candidate_board(i, 3)
            neighbors = int(board.sum()) - int(board[1,1])
            expected = int(neighbors == 3 or (board[1,1] == 1 and neighbors == 2))
            for boundary in Boundary:
                self.assertEqual(int(step(board, boundary)[1,1]), expected)

    def test_torus_complete_3x3_analytic_distribution(self):
        images = {}
        for i in range(512):
            board = candidate_board(i, 3)
            k = int(board.sum())
            expected = np.ones((3,3), np.uint8) if k == 3 else board if k == 4 else np.zeros((3,3), np.uint8)
            result = step(board, Boundary.WRAP)
            np.testing.assert_array_equal(result, expected)
            images[result.tobytes()] = images.get(result.tobytes(), 0)+1
        self.assertEqual(len(images), 128)
        self.assertEqual(images[np.zeros((3,3), np.uint8).tobytes()], 302)
        self.assertEqual(images[np.ones((3,3), np.uint8).tobytes()], 84)

    def test_wrap_horizontal_vertical_diagonal(self):
        for pos in [(0,4),(4,0),(4,4)]:
            board = np.zeros((5,5), np.uint8)
            board[pos] = 1
            self.assertEqual(int(neighbor_counts(board, Boundary.WRAP)[0,0]), 1)
        board = np.zeros((5,5), np.uint8)
        board[0,4] = board[4,0] = board[4,4] = 1
        self.assertEqual(int(step(board, Boundary.WRAP)[0,0]), 1)

    def test_fixed_live_empty_and_full(self):
        empty = np.zeros((5,5), np.uint8)
        counts = neighbor_counts(empty, Boundary.FIXED_ONES)
        self.assertEqual(int(counts[0,0]), 5)
        self.assertEqual(int(counts[0,2]), 3)
        self.assertEqual(int(counts[2,2]), 0)
        expected = np.array([[0,1,1,1,0],[1,0,0,0,1],[1,0,0,0,1],
                             [1,0,0,0,1],[0,1,1,1,0]], dtype=np.uint8)
        np.testing.assert_array_equal(step(empty, Boundary.FIXED_ONES), expected)
        for boundary in Boundary:
            self.assertFalse(step(np.ones((5,5), np.uint8), boundary).any())

    def test_fixed_corners_all_3x3_inputs(self):
        for i in range(512):
            result = step(candidate_board(i,3), Boundary.FIXED_ONES)
            self.assertEqual(int(result[[0,0,2,2],[0,2,0,2]].sum()), 0)

    def test_dtype_validation_and_no_mutation(self):
        board = np.ones((3,3), dtype=bool)
        original = board.copy()
        for boundary in Boundary:
            np.testing.assert_array_equal(neighbor_counts(board,boundary), np.full((3,3),8))
            self.assertFalse(step(board,boundary).any())
        np.testing.assert_array_equal(board, original)
        for bad in ([[0,2],[0,0]], [[0,0.5],[0,1]], [[0,-1],[0,0]], [], [1,0]):
            with self.assertRaises(ValueError):
                step(bad, Boundary.WRAP)
        with self.assertRaises(ValueError):
            GameOfLife(3).set_state(np.full((3,3), 0.5))

    def test_multistep_sync_blinker_and_batch(self):
        board = np.zeros((5,5), np.uint8)
        board[2,1:4] = 1
        expected = np.zeros_like(board)
        expected[1:4,2] = 1
        np.testing.assert_array_equal(step(board,Boundary.WRAP),expected)
        game = GameOfLife(5).set_state(board)
        history = game.run(4)
        np.testing.assert_array_equal(history[1],expected)
        np.testing.assert_array_equal(history[4],board)
        batch = np.stack([candidate_board(i,3) for i in range(512)])
        for boundary in Boundary:
            np.testing.assert_array_equal(step_batch(batch,boundary),
                                          np.stack([step(b,boundary) for b in batch]))
            single = batch[41].copy()
            for _ in range(5):
                single = step(single,boundary)
            wrapped = GameOfLife(3,boundary).set_state(batch[41]).run(5)
            np.testing.assert_array_equal(wrapped[-1],single)


class SearchTests(unittest.TestCase):
    def test_candidate_mapping_complete(self):
        boards = [candidate_board(i,3).tobytes() for i in range(512)]
        self.assertEqual(len(set(boards)),512)
        self.assertEqual(candidate_board(1,3).tolist(), [[1,0,0],[0,0,0],[0,0,0]])
        self.assertEqual(int(candidate_board(1 << 399,20)[19,19]), 1)

    def test_random_and_manual(self):
        raw = make_target(4,42)
        np.testing.assert_array_equal(raw,make_target(4,42))
        masked = make_target(4,42,True)
        copy = raw.copy()
        copy[[0,0,3,3],[0,3,0,3]] = 0
        np.testing.assert_array_equal(masked,copy)
        manual = np.ones((3,3),np.uint8)
        with self.assertWarns(UserWarning):
            np.testing.assert_array_equal(make_target(3,42,True,manual),manual)
        self.assertTrue(manual.all())

    def test_complete_streamed_results_and_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = run_experiment(3,manual_target=np.zeros((3,3)),output_dir=tmp,quiet=True)
            documents = [json.loads(Path(r['output_path']).read_text()) for r in results]
            self.assertEqual(documents[0]['target_board'],documents[1]['target_board'])
            self.assertEqual(documents[0]['predecessor_count'],302)
            for d in documents:
                boundary = Boundary.WRAP if d['boundary']=='torus' else Boundary.FIXED_ONES
                self.assertTrue(d['complete_enumeration'])
                self.assertEqual(d['checked_candidates'],512)
                self.assertEqual(d['predecessor_count'],len(d['predecessors']))
                indices=[]
                for number, rec in enumerate(d['predecessors'],1):
                    self.assertEqual(rec['solution_number'],number)
                    np.testing.assert_array_equal(rec['board'],candidate_board(rec['candidate_index'],3))
                    np.testing.assert_array_equal(step(rec['board'],boundary),d['target_board'])
                    indices.append(rec['candidate_index'])
                self.assertEqual(indices, sorted(set(indices)))
                self.assertEqual(d['time_to_first_predecessor_seconds'],d['predecessors'][0]['time_found_seconds'])
            self.assertEqual(len(list(Path(tmp).iterdir())),2)

    def test_timeout_without_fund_is_unknown(self):
        with tempfile.TemporaryDirectory() as tmp:
            for d in run_experiment(3,max_runtime_seconds=0,output_dir=tmp,quiet=True):
                self.assertFalse(d['complete_enumeration'])
                self.assertIsNone(d['has_predecessor'])
                self.assertIsNone(d['exact_predecessor_count'])
                self.assertEqual(d['abort_reason'],'timeout')
                json.loads(Path(d['output_path']).read_text())

    def test_early_stop_after_solution_is_lower_bound(self):
        calls=0
        def stop():
            nonlocal calls
            calls+=1
            return calls>1
        with tempfile.TemporaryDirectory() as tmp:
            d=search(np.zeros((3,3)),Boundary.WRAP,Path(tmp)/'one.json',{},
                     stop_requested=stop,quiet=True)
            self.assertEqual(d['checked_candidates'],1)
            self.assertEqual(d['predecessor_count'],1)
            self.assertTrue(d['has_predecessor'])
            self.assertFalse(d['predecessor_count_is_exact'])
            self.assertIsNone(d['exact_predecessor_count'])

    def test_ctrl_c_finalizes_both_jsons(self):
        # Echtes SIGINT waehrend eines Schritts; Handler beendet an sicherer Grenze.
        from gol import brute_force
        original=brute_force.step
        def interrupt(board,boundary):
            signal.raise_signal(signal.SIGINT)
            return original(board,boundary)
        with tempfile.TemporaryDirectory() as tmp, patch.object(brute_force,'step',interrupt):
            results=run_experiment(3,output_dir=tmp,quiet=True)
            self.assertEqual([r['checked_candidates'] for r in results],[1,0])
            for r in results:
                self.assertEqual(r['abort_reason'],'manual_interrupt')
                self.assertFalse(r['complete_enumeration'])
                json.loads(Path(r['output_path']).read_text())

    def test_unreachable_and_limits(self):
        target=np.zeros((3,3)); target[0,0]=1
        with tempfile.TemporaryDirectory() as tmp:
            for r in run_experiment(3,manual_target=target,output_dir=tmp,quiet=True):
                self.assertFalse(r['has_predecessor'])
                self.assertEqual(r['exact_predecessor_count'],0)
        for limit in [-1,float('nan'),float('inf')]:
            with self.assertRaises(ValueError):
                run_experiment(max_runtime_seconds=limit)
        with self.assertRaises(ValueError):
            make_target(2,42)


if __name__=='__main__':
    unittest.main()
