import unittest
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from gol.core import Boundary, step, step_batch
from gol.local_repair import repair, repair_mask
from gol.brute_force import candidate_board
from local_repair_worker import RepairWorker


class RepairTests(unittest.TestCase):
    def test_mask_boundaries(self):
        e=np.zeros((7,7),bool);e[0,0]=True
        wrap=repair_mask(e,Boundary.WRAP,1);fixed=repair_mask(e,Boundary.FIXED_ONES,1)
        self.assertEqual(wrap.sum(),9);self.assertTrue(wrap[-1,-1])
        self.assertEqual(fixed.sum(),4);self.assertFalse(fixed[-1,-1])

    def test_valid_unchanged_without_sat(self):
        rng=np.random.default_rng(5)
        for b in Boundary:
            a=rng.integers(0,2,(5,5),dtype=np.uint8)
            with patch('gol.local_repair.Solver',side_effect=AssertionError('SAT not needed')):
                r=repair(step(a,b),a,b)
            self.assertEqual(r['status'],'ALREADY_VALID')
            np.testing.assert_array_equal(r['predecessor'],a)

    def test_repaired_board_preserves_frozen_cells(self):
        for b in Boundary:
            truth=np.zeros((9,9),np.uint8);truth[4,3:6]=1
            wrong=truth.copy();wrong[4,4]=0
            target=step(truth,b);errors=step(wrong,b)!=target
            r=repair(target,wrong,b)
            self.assertEqual(r['status'],'REPAIRED')
            mask=repair_mask(errors,b,r['attempts'][-1]['radius'])
            self.assertFalse(mask.all())
            out=np.array(r['predecessor'],np.uint8)
            np.testing.assert_array_equal(out[~mask],wrong[~mask])
            np.testing.assert_array_equal(step(out,b),target)

    def test_all_small_targets_against_exhaustive_oracle(self):
        boards=np.stack([candidate_board(i,3) for i in range(512)])
        zero=np.zeros((3,3),np.uint8)
        for b in Boundary:
            reachable={x.tobytes() for x in step_batch(boards,b)}
            for target in boards:
                r=repair(target,zero,b)
                self.assertEqual(r['valid'],target.tobytes() in reachable)
                if not r['valid']:
                    self.assertEqual(r['status'],'UNSAT')
                    np.testing.assert_array_equal(r['predecessor'],zero)

    def test_hard_timeout_and_worker_recovery(self):
        worker=RepairWorker()
        try:
            candidate=np.zeros((5,5),np.uint8);target=np.ones((5,5),np.uint8)
            r=worker.measure(target,candidate,'torus',1e-9)
            self.assertEqual(r['status'],'TIMEOUT');self.assertFalse(r['valid'])
            np.testing.assert_array_equal(r['predecessor'],candidate)
            truth=candidate.copy();truth[2,1:4]=1
            r=worker.measure(step(truth,Boundary.WRAP),candidate,'torus',3.)
            self.assertEqual(r['status'],'REPAIRED')
        finally:worker.close()

    def test_local_unsat_is_not_global_and_expansion_can_repair(self):
        data=json.loads((Path(__file__).parent/'fixtures/local_repair_expansion.json').read_text())
        target=np.array(data['target'],np.uint8);candidate=np.array(data['original'],np.uint8)
        b=Boundary.FIXED_ONES if data['condition']=='fixed_live' else Boundary.WRAP
        small=repair(target,candidate,b,(1,))
        self.assertEqual(small['status'],'LOCAL_UNSAT')
        np.testing.assert_array_equal(small['predecessor'],candidate)
        expanded=repair(target,candidate,b,(1,2,3))
        self.assertEqual(expanded['status'],'REPAIRED')
        np.testing.assert_array_equal(step(np.array(expanded['predecessor'],np.uint8),b),target)


if __name__=='__main__':unittest.main()
