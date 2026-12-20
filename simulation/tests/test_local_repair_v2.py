import unittest
import json
from pathlib import Path
import numpy as np
from gol.core import Boundary,step,step_batch
from gol.brute_force import candidate_board
from gol.local_repair_v2 import repair
from gol.local_repair import repair as legacy
from local_repair_worker import RepairWorker

class ImprovedRepairTests(unittest.TestCase):
    def test_all_small_targets_against_exhaustive_reference(self):
        boards=np.stack([candidate_board(i,3) for i in range(512)])
        for b in Boundary:
            reachable={x.tobytes() for x in step_batch(boards,b)}
            for target in boards:
                r=repair(target,np.zeros((3,3),np.uint8),b)
                self.assertEqual(r['valid'],target.tobytes() in reachable)
                self.assertNotEqual(r['status'],'LOCAL_UNSAT')

    def test_reachable_target_no_longer_rejected_by_frozen_cells(self):
        d=json.loads((Path(__file__).parent/'fixtures/local_repair_fallback.json').read_text())
        target=np.array(d['target'],np.uint8);original=np.array(d['original'],np.uint8)
        b=Boundary.FIXED_ONES
        self.assertEqual(legacy(target,original,b)['status'],'LOCAL_UNSAT')
        r=repair(target,original,b)
        self.assertTrue(r['valid']);self.assertTrue(r['attempts'][-1]['global_scope'])
        np.testing.assert_array_equal(step(np.array(r['predecessor'],np.uint8),b),target)

    def test_process_uses_improved_strategy(self):
        worker=RepairWorker('bounded')
        try:
            original=np.zeros((5,5),np.uint8);truth=original.copy();truth[2,1:4]=1
            r=worker.measure(step(truth,Boundary.WRAP),original,'torus',5.)
            self.assertTrue(r['valid']);self.assertEqual(r['strategy'],'bounded_local_then_sat')
        finally:worker.close()

    def test_selected_global_solver_is_used(self):
        original=np.zeros((3,3),np.uint8)
        target=np.ones((3,3),np.uint8)
        for name in ('cadical195','cadical300'):
            r=repair(target,original,Boundary.WRAP,compact=True,global_solver=name)
            self.assertEqual(r['global_solver'],name)
            self.assertEqual(r['attempts'][-1]['solver'],name)
            self.assertTrue(r['attempts'][-1]['global_scope'])

    def test_local_only_preserves_prediction_when_region_is_too_large(self):
        original=np.zeros((5,5),np.uint8);target=np.ones((5,5),np.uint8)
        r=repair(target,original,Boundary.WRAP,compact=True,global_fallback=False)
        self.assertEqual(r['status'],'LOCAL_LIMIT')
        self.assertFalse(r['valid']);self.assertEqual(r['attempts'],[])
        np.testing.assert_array_equal(r['predecessor'],original)

if __name__=='__main__':unittest.main()
