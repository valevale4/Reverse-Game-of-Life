import unittest
import numpy as np
from pysat.solvers import Solver
from gol.core import Boundary,step,step_batch
from gol.brute_force import candidate_board
from gol.sat_encoding import decode_model,blocking_clause
from gol.restricted_encoding import encode_restricted
from gol.local_repair_v2 import repair

class RestrictedEncodingTests(unittest.TestCase):
    def test_complete_solution_sets_against_brute_force(self):
        rng=np.random.default_rng(19)
        boards=np.stack([candidate_board(i,3) for i in range(512)])
        for boundary in Boundary:
            outputs=step_batch(boards,boundary)
            for count in (0,1,3,6,9):
                for case in range(4):
                    candidate=boards[int(rng.integers(512))];free=np.zeros(9,bool)
                    free[rng.choice(9,count,replace=False)]=True;free=free.reshape(3,3)
                    target=outputs[int(rng.integers(512))] if case<3 else np.ones((3,3),np.uint8)
                    expected={b.tobytes() for b,y in zip(boards,outputs)
                              if np.array_equal(y,target) and np.array_equal(b[~free],candidate[~free])}
                    cnf=encode_restricted(target,candidate,free,boundary);found=set()
                    with Solver(name='cadical300') as solver:
                        for clause in cnf.clauses:solver.add_clause(clause)
                        while solver.solve():
                            board=decode_model(solver.get_model(),3);found.add(board.tobytes())
                            solver.add_clause(blocking_clause(board))
                    self.assertEqual(found,expected)

    def test_compact_repair_frozen_region(self):
        for boundary in Boundary:
            truth=np.zeros((9,9),np.uint8);truth[4,3:6]=1
            candidate=truth.copy();candidate[4,4]=0
            r=repair(step(truth,boundary),candidate,boundary,compact=True)
            self.assertTrue(r['valid']);self.assertFalse(r['attempts'][-1]['global_scope'])
            np.testing.assert_array_equal(step(np.array(r['predecessor'],np.uint8),boundary),step(truth,boundary))

if __name__=='__main__':unittest.main()
