import unittest
import json
from pathlib import Path
from itertools import product
import numpy as np
from pysat.solvers import Solver
from gol.core import Boundary,step
from gol.regional_repair import components,encode_region,repair
from gol.local_repair import repair_mask
from local_repair_worker import RepairWorker
from validate_local_repair import forward


class RegionalRepairTests(unittest.TestCase):
    def test_dependency_components_and_wrap(self):
        free=np.zeros((12,12),bool);free[1,0]=free[1,11]=True
        self.assertEqual(len(components(free,Boundary.WRAP)),1)
        self.assertEqual(len(components(free,Boundary.FIXED_ONES)),2)
        free[:]=False;free[2,2]=free[2,4]=free[2,6]=True
        self.assertEqual(len(components(free,Boundary.WRAP)),1)
        free[2,6]=False;free[9,9]=True
        groups=components(free,Boundary.FIXED_ONES)
        self.assertEqual(len(groups),2)
        self.assertFalse((repair_mask(groups[0],Boundary.FIXED_ONES,1)&repair_mask(groups[1],Boundary.FIXED_ONES,1)).any())

    def test_region_model_sets_against_independent_enumeration(self):
        rng=np.random.default_rng(51)
        for boundary in Boundary:
            for count in (1,3,6,9):
                candidate=rng.integers(0,2,(5,5),dtype=np.uint8)
                target=forward(rng.integers(0,2,(5,5),dtype=np.uint8),boundary is Boundary.WRAP)
                mask=np.zeros((5,5),bool)
                for i in rng.choice(25,count,replace=False):mask.flat[i]=True
                cnf,cells,affected=encode_region(target,candidate,mask,boundary)
                expected=set()
                for bits in product((0,1),repeat=count):
                    board=candidate.copy()
                    for p,bit in zip(cells,bits):board[p]=bit
                    if np.array_equal(forward(board,boundary is Boundary.WRAP)[affected],target[affected]):expected.add(bits)
                found=set()
                with Solver(name='cadical195') as solver:
                    for clause in cnf.clauses:solver.add_clause(clause)
                    while solver.solve():
                        model={abs(v):int(v>0) for v in solver.get_model()}
                        bits=tuple(model[i+1] for i in range(count));found.add(bits)
                        solver.add_clause([-(i+1) if bit else i+1 for i,bit in enumerate(bits)])
                self.assertEqual(found,expected)

    def test_two_distant_errors_are_repaired_separately(self):
        for boundary in Boundary:
            truth=np.zeros((24,24),np.uint8)
            truth[6,5:8]=1;truth[17,16:19]=1
            candidate=truth.copy();candidate[6,6]=0;candidate[17,17]=0
            target=step(truth,boundary)
            r=repair(target,candidate,boundary)
            self.assertTrue(r['valid']);self.assertEqual(r['committed_regions'],2)
            self.assertEqual(r['attempts'][0]['components_in_round'],2)
            self.assertTrue(all(a['variables']<truth.size for a in r['attempts']))
            np.testing.assert_array_equal(forward(np.array(r['predecessor']),boundary is Boundary.WRAP),target)

    def test_worker_shared_deadline_and_recovery(self):
        truth=np.zeros((9,9),np.uint8);truth[4,3:6]=1
        target=step(truth,Boundary.WRAP);candidate=np.zeros_like(truth)
        w=RepairWorker('regions')
        try:
            r=w.measure(target,candidate,'torus',1e-6)
            self.assertEqual(r['status'],'TIMEOUT');self.assertIsNone(w.process)
            np.testing.assert_array_equal(r['predecessor'],candidate)
            r=w.measure(target,candidate,'torus',5.)
            self.assertTrue(r['valid']);self.assertEqual(r['strategy'],'independent_regions')
        finally:w.close()

    def test_expansion_merges_coupled_regions(self):
        errors=np.zeros((20,20),bool);errors[10,3]=errors[10,10]=True
        self.assertEqual(len(components(repair_mask(errors,Boundary.FIXED_ONES,1),Boundary.FIXED_ONES)),2)
        self.assertEqual(len(components(repair_mask(errors,Boundary.FIXED_ONES,3),Boundary.FIXED_ONES)),1)
        case=json.loads((Path(__file__).parent/'fixtures/local_repair_expansion.json').read_text())
        target=np.array(case['target'],np.uint8);candidate=np.array(case['original'],np.uint8)
        r=repair(target,candidate,Boundary.FIXED_ONES)
        self.assertTrue(r['valid'])
        self.assertTrue(any(a['status']=='UNSAT' and a['radius']==1 for a in r['attempts']))
        self.assertGreater(r['attempts'][-1]['radius'],1)

    def test_unhinted_worker_keeps_exact_region_constraints(self):
        truth=np.zeros((9,9),np.uint8);truth[4,3:6]=1
        target=step(truth,Boundary.WRAP);candidate=truth.copy();candidate[4,4]=0
        w=RepairWorker('regions_unhinted')
        try:
            r=w.measure(target,candidate,'torus',5.)
            self.assertTrue(r['valid']);self.assertFalse(r['phase_hints'])
            self.assertFalse(r['global_fallback'])
            np.testing.assert_array_equal(forward(np.array(r['predecessor']),True),target)
        finally:w.close()

if __name__=='__main__':unittest.main()
