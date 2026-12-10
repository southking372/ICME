import unittest
import numpy as np
from .late_semantic_fusion import align_probabilities,evaluate,gates

class LateTests(unittest.TestCase):
    def test_alignment_and_label_check(self):
        q=np.array([[[.8,.2,0,0,0,0,0],[.1,.9,0,0,0,0,0]]],np.float32)
        mapped=align_probabilities(q,['b','a'],[0,1],['a','b'],np.array([1,0]))
        np.testing.assert_equal(mapped,q[:,[1,0]])
        with self.assertRaises(ValueError):align_probabilities(q,['b','a'],[1,1],['a','b'],np.array([1,0]))

    def test_alpha_zero_preserves_perfect_baseline(self):
        y=np.arange(7);base=np.eye(7,dtype=np.float32)*.94+.06/7
        branch=np.roll(base,1,axis=1)[None]
        result=evaluate(branch,[1],{'cnn':base},y)['cnn']
        self.assertAlmostEqual(result['macro_f1'],1)
        self.assertEqual(result['alpha'],0)
        self.assertEqual(result['gain_percentage_points'],0)

    def test_gate_bounds(self):
        b=np.array([[.99,.01,0,0,0,0,0],[1/7]*7],np.float32)
        for _,g in gates(b,b):
            self.assertTrue(np.isfinite(g).all())
            self.assertTrue(np.all((g>=0)&(g<=1)))

if __name__=='__main__':unittest.main()
