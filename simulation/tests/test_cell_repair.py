import unittest
import numpy as np
from gol.core import Boundary
from gol.cell_repair import flip_gains,repair
from validate_local_repair import forward
from local_repair_worker import RepairWorker

class CellRepairTests(unittest.TestCase):
    def test_all_single_flip_scores_against_scalar_forward(self):
        rng=np.random.default_rng(912)
        for boundary in Boundary:
            for n in (3,5,9):
                for _ in range(3):
                    candidate=rng.integers(0,2,(n,n),dtype=np.uint8)
                    target=rng.integers(0,2,(n,n),dtype=np.uint8)
                    wrap=boundary is Boundary.WRAP
                    old=np.count_nonzero(forward(candidate,wrap)!=target)
                    gains=flip_gains(target,candidate,boundary)
                    for i in range(n*n):
                        changed=candidate.copy();changed.flat[i]^=1
                        self.assertEqual(gains.flat[i],old-np.count_nonzero(forward(changed,wrap)!=target))

    def test_descent_is_monotone_and_deterministic(self):
        rng=np.random.default_rng(13)
        for boundary in Boundary:
            candidate=rng.integers(0,2,(9,9),dtype=np.uint8)
            target=forward(rng.integers(0,2,(9,9),dtype=np.uint8),boundary is Boundary.WRAP)
            r=repair(target,candidate,boundary);again=repair(target,candidate,boundary)
            self.assertEqual(r['greedy_flips'],again['greedy_flips'])
            current=candidate.copy();old=r['wrong_before']
            for index in r['greedy_flips']:
                current.flat[index]^=1
                wrong=np.count_nonzero(forward(current,boundary is Boundary.WRAP)!=target)
                self.assertLess(wrong,old);old=wrong
            self.assertEqual(old,r['wrong_after']);self.assertLessEqual(len(r['greedy_flips']),32)
            np.testing.assert_array_equal(current,r['predecessor'])

    def test_worker_combination_and_pure_local(self):
        truth=np.zeros((9,9),np.uint8);truth[4,3:6]=1
        candidate=truth.copy();candidate[4,4]=0;target=forward(truth,True)
        for strategy in ('greedy','greedy_compact','greedy_local'):
            w=RepairWorker(strategy)
            try:
                r=w.measure(target,candidate,'torus',5)
                self.assertTrue(r['valid'])
                np.testing.assert_array_equal(forward(np.array(r['predecessor']),True),target)
            finally:w.close()

if __name__=='__main__':unittest.main()
