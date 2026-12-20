"""Korrektheit: Forward, SAT/UNSAT und ganze Loesungsmengen."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from gol.core import Boundary, step, step_batch
from gol.brute_force import candidate_board
from gol.sat import LifeSAT
from gol.sat_encoding import encode_predecessor, local_clauses, blocking_clause, decode_model
ROOT = Path(__file__).resolve().parents[1]

class SATTests(unittest.TestCase):
    def test_all_3x3_targets_both_boundaries_against_exhaustive_forward(self):
        boards=np.stack([candidate_board(i,3) for i in range(512)])
        for boundary in Boundary:
            preimages={}
            for board,target in zip(boards,step_batch(boards,boundary)):
                preimages.setdefault(target.tobytes(),set()).add(board.tobytes())
            for target in boards:
                with self.subTest(boundary=boundary,target=target.tolist()):
                    result=LifeSAT(target,boundary).enumerate_predecessors(limit=None)
                    expected=preimages.get(target.tobytes(),set())
                    self.assertTrue(result.complete)
                    self.assertEqual(result.status,'SAT' if expected else 'UNSAT')
                    self.assertEqual(result.exact_count,len(expected))
                    self.assertEqual({b.tobytes() for b in result.states},expected)
                    self.assertEqual(result.count,len({b.tobytes() for b in result.states}))
                    for b in result.states: np.testing.assert_array_equal(step(b,boundary),target)

    def test_local_cnf_truth_tables(self):
        for boundary in Boundary:
            for r,c in ((0,0),(0,1),(1,1)):
                for target_bit in (0,1):
                    clauses=local_clauses(3,r,c,target_bit,boundary)
                    for i in range(512):
                        board=candidate_board(i,3);bits=board.ravel()
                        satisfied=all(any(bool(bits[abs(lit)-1])==(lit>0) for lit in clause) for clause in clauses)
                        self.assertEqual(satisfied,int(step(board,boundary)[r,c])==target_bit)

    def test_stored_reference_results(self):
        for path in sorted((ROOT/'auswertungen/bruteforce/results').glob('*.json')):
            d=json.loads(path.read_text())
            if not d.get('complete_enumeration'): continue
            boundary=Boundary.WRAP if d['boundary']=='torus' else Boundary.FIXED_ONES
            with self.subTest(file=path.name):
                result=LifeSAT(d['target_board'],boundary).enumerate_predecessors(limit=None)
                self.assertTrue(result.complete)
                self.assertEqual(result.count,d['predecessor_count'])
                expected={np.asarray(r['board'],np.uint8).tobytes() for r in d['predecessors']}
                self.assertEqual({b.tobytes() for b in result.states},expected)

    def test_first_predecessor_and_hint(self):
        rng=np.random.default_rng(12)
        for n in (4,5):
            source=(rng.random((n,n))<0.5).astype(np.uint8)
            for boundary in Boundary:
                target=step(source,boundary);result=LifeSAT(target,boundary).solve(hint=source)
                self.assertEqual(result.status,'SAT')
                np.testing.assert_array_equal(step(result.state,boundary),target)

    def test_fixed_live_corner_contradiction(self):
        target=np.zeros((5,5),np.uint8);target[0,0]=1
        result=LifeSAT(target,Boundary.FIXED_ONES).solve()
        self.assertEqual(result.status,'UNSAT');self.assertIs(result.sat,False);self.assertIsNone(result.state)

    def test_limits_are_lower_bounds(self):
        problem=LifeSAT(np.zeros((3,3),np.uint8),Boundary.WRAP)
        result=problem.enumerate_predecessors(limit=2)
        self.assertEqual(result.count,2);self.assertFalse(result.complete)
        self.assertIsNone(result.exact_count);self.assertEqual(result.stop_reason,'limit')
        self.assertNotEqual(result.states[0].tobytes(),result.states[1].tobytes())
        self.assertEqual(problem.enumerate_predecessors(limit=None).count,302)

    def test_unknown_never_unsat(self):
        problem=LifeSAT(np.zeros((3,3),np.uint8),Boundary.WRAP)
        with patch.object(LifeSAT,'_solve',return_value=None):
            self.assertIsNone(problem.solve(conf_budget=1).sat)
            result=problem.enumerate_predecessors(conf_budget=1)
            self.assertEqual(result.status,'UNKNOWN');self.assertFalse(result.complete);self.assertIsNone(result.exact_count)

    def test_forward_validation_cannot_be_disabled(self):
        problem=LifeSAT(np.ones((3,3),np.uint8),Boundary.WRAP)
        with patch('gol.sat.decode_model',return_value=np.zeros((3,3),np.uint8)):
            with self.assertRaises(RuntimeError): problem.solve()
            with self.assertRaises(RuntimeError): problem.enumerate_predecessors()

    def test_variable_mapping_and_blocking(self):
        board=candidate_board(37,3);block=blocking_clause(board)
        self.assertEqual({abs(l) for l in block},set(range(1,10)))
        for i in range(512):
            bits=candidate_board(i,3).ravel()
            self.assertEqual(any(bool(bits[abs(l)-1])==(l>0) for l in block),i!=37)
        np.testing.assert_array_equal(decode_model(list(reversed([-l for l in block])),3),board)
        for boundary in Boundary: self.assertEqual(encode_predecessor(board,boundary).nv,9)

    def test_invalid_inputs(self):
        for target in ([[0,2,0]]*3,[[0,0.5,0]]*3,np.zeros((2,2)),np.zeros((3,4)),[]):
            with self.assertRaises(ValueError): LifeSAT(target,Boundary.WRAP)
        with self.assertRaises(ValueError): LifeSAT(np.zeros((3,3)),'wrap')
        p=LifeSAT(np.zeros((3,3)),Boundary.WRAP)
        for value in (0,-1,True,1.5):
            with self.assertRaises(ValueError): p.enumerate_predecessors(limit=value)
            with self.assertRaises(ValueError): p.solve(conf_budget=value)

if __name__=='__main__': unittest.main()
