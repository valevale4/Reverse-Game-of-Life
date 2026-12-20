import unittest
from analyze_leaky_repair_comparison import aggregate

class ComparisonTests(unittest.TestCase):
    def test_cell_weighting_is_not_board_weighting(self):
        rows=[dict(n=5,valid=False,wrong=5,seconds=.1,status='IMPROVED'),
              dict(n=20,valid=True,wrong=0,seconds=.3,status='REPAIRED')]
        r=aggregate(rows)
        self.assertEqual(r['validity'],.5)
        self.assertAlmostEqual(r['target_cell_accuracy'],1-5/425)
        self.assertAlmostEqual(r['mean_seconds'],.2)

    def test_missing_sat_candidate_does_not_become_perfect_cell_accuracy(self):
        rows=[dict(n=20,valid=False,wrong=None,seconds=60,status='TIMEOUT'),
              dict(n=20,valid=True,wrong=None,seconds=.1,status='SAT')]
        r=aggregate(rows)
        self.assertIsNone(r['target_cell_accuracy'])
        self.assertEqual(r['timeouts'],1);self.assertEqual(r['valid'],1)

if __name__=='__main__':unittest.main()
