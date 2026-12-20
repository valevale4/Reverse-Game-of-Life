import unittest
import numpy as np
from pysat.solvers import Solver
from gol.core import Boundary, step
from gol.cell_repair import flip_gains, repair
from gol.restricted_encoding import encode_restricted
from gol.rect_grid import decode_rect
from run_hslu_cases import scalar_forward


class RectRepairTests(unittest.TestCase):
    def test_every_flip_against_independent_forward(self):
        rng = np.random.default_rng(812)
        for shape in ((3, 4), (7, 17), (7, 20)):
            for boundary in Boundary:
                candidate = rng.integers(0, 2, shape, dtype=np.uint8)
                target = rng.integers(0, 2, shape, dtype=np.uint8)
                before = np.count_nonzero(scalar_forward(candidate, boundary) != target)
                gains = flip_gains(target, candidate, boundary)
                for i in range(candidate.size):
                    changed = candidate.copy()
                    changed.flat[i] ^= 1
                    self.assertEqual(gains.flat[i], before - np.count_nonzero(scalar_forward(changed, boundary) != target))

    def test_local_encoding_and_frozen_cells(self):
        rng = np.random.default_rng(813)
        for shape in ((3, 4), (7, 17)):
            for boundary in Boundary:
                truth = rng.integers(0, 2, shape, dtype=np.uint8)
                target = scalar_forward(truth, boundary)
                free = np.zeros(shape, dtype=bool)
                free[1:3, 1:3] = True
                candidate = truth.copy()
                candidate[free] ^= 1
                cnf = encode_restricted(target, candidate, free, boundary)
                with Solver(name='glucose3', bootstrap_with=cnf.clauses) as solver:
                    self.assertTrue(solver.solve())
                    result = decode_rect(solver.get_model(), shape)
                np.testing.assert_array_equal(result[~free], candidate[~free])
                np.testing.assert_array_equal(scalar_forward(result, boundary), target)

    def test_repair_rectangular(self):
        for boundary in Boundary:
            truth = np.zeros((7, 17), np.uint8)
            truth[3, 6:9] = 1
            candidate = truth.copy()
            candidate[3, 7] = 0
            target = step(truth, boundary)
            for with_sat in (False, True):
                result = repair(target, candidate, boundary, with_sat=with_sat, global_fallback=False)
                self.assertTrue(result['valid'])
                np.testing.assert_array_equal(scalar_forward(np.array(result['predecessor']), boundary), target)


if __name__ == '__main__':
    unittest.main()
