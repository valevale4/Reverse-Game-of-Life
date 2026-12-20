"""Klassifikation gegen vollstaendige skalare Referenz, inklusive Abbruch."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from run_density_batch import make_cases, run_case, atomic_json
from analyze_density_batch import analyze, read_result, classification
from gol.core import step, Boundary
from gol.brute_force import candidate_board

class DensityTests(unittest.TestCase):
    def test_classification_against_exhaustive_reference(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp)
            cases=make_cases(3,[0.1,0.3,0.9],2,0,['torus','fixed_live'])
            atomic_json(folder/'targets.json',dict(schema='life_density_targets_v1',cases=cases))
            observed=set()
            for case in cases:
                boundary=Boundary.WRAP if case['boundary']=='torus' else Boundary.FIXED_ONES
                expected={i for i in range(512) if np.array_equal(step(candidate_board(i,3),boundary),case['target_board'])}
                cls='2+' if len(expected)>=2 else str(len(expected))
                observed.add(cls)
                for method in ('bruteforce','sat'):
                    run_case(case,method,tmp,37,None)
                    meta,bits=read_result(folder/method/(case['case_id']+'.json'),case)
                    actual=bits
                    self.assertEqual(classification(meta),cls)
                    self.assertEqual(len(actual),min(2,len(expected)))
                    self.assertTrue(actual <= expected)
                    self.assertEqual(meta['complete_enumeration'],len(expected)<2)
                    self.assertEqual(meta['exact_predecessor_count'],len(expected) if len(expected)<2 else None)
                    self.assertTrue(meta['classification_complete'])
            self.assertEqual(observed,{'0','1','2+'})
            groups, comparisons, problems=analyze(folder)
            self.assertFalse(problems)
            self.assertTrue(all(c['status']=='match' for c in comparisons))
            for g in groups:
                self.assertEqual(g['zero']+g['one']+g['multiple'],g['complete'])

    def test_incomplete_is_not_zero_or_one(self):
        for count in (0,1):
            self.assertIsNone(classification(dict(predecessor_count=count,complete_enumeration=False)))
        self.assertEqual(classification(dict(predecessor_count=2,complete_enumeration=False)),'2+')

    def test_huge_fixed_live_case_stops_at_two(self):
        with TemporaryDirectory() as tmp:
            case=make_cases(5,[0.1],1,3,['fixed_live'])[0]
            for method in ('bruteforce','sat'):
                run_case(case,method,tmp,8192,None)
                meta,_=read_result(Path(tmp)/method/(case['case_id']+'.json'),case)
                self.assertEqual(meta['predecessor_count'],2)
                self.assertEqual(meta['stop_reason'],'solution_limit')
                self.assertFalse(meta['complete_enumeration'])
                self.assertTrue(meta['classification_complete'])
                if method=='bruteforce':
                    self.assertLess(meta['checked_candidates'],meta['total_candidates'])

    def test_large_sat_boards_and_sparse_solution_storage(self):
        with TemporaryDirectory() as tmp:
            for n in (10,15,20):
                for case in make_cases(n,[0.0],1,0,['torus','fixed_live']):
                    run_case(case,'sat',tmp,8192,None)
                    meta,ids=read_result(Path(tmp)/'sat'/(case['case_id']+'.json'),case)
                    self.assertEqual(classification(meta),'2+')
                    self.assertEqual(len(ids),2)
                    self.assertIsInstance(ids,set)

if __name__=='__main__':
    unittest.main()
