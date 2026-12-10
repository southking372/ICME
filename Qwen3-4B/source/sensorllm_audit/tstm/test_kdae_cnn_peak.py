import unittest
import numpy as np
from .kdae_cnn_peak import padded_raw


class KDAECNNTests(unittest.TestCase):
    def test_variable_padding_missing_frame_and_timeline(self):
        a=dict(values=np.array([[1.,2.],[np.nan,np.nan],[3.,6.]],np.float32),
               valid=np.array([[True,True],[False,False],[True,True]]))
        b=dict(values=np.array([[3.,6.]],np.float32),valid=np.ones((1,2),bool))
        x,m=padded_raw([a,b],np.array([1.,2.]),np.array([2.,4.]),5)
        np.testing.assert_array_equal(m,[[1,1,1,0,0],[1,0,0,0,0]])
        np.testing.assert_array_equal(x[0,:3],[[0,0],[0,0],[1,1]])
        np.testing.assert_array_equal(x[1,1:],np.zeros((4,2)))
        self.assertTrue(np.isfinite(x).all())

    def test_cnn_masked_padding_invariance(self):
        try:import torch
        except ImportError:self.skipTest('Torch needed')
        from .strong_readout_search import build_model,CONFIGS
        torch.set_num_threads(1)
        for cfg in CONFIGS:
            model=build_model('raw_only',cfg).eval()
            x=torch.randn(1,35,61);mask=torch.ones(1,35,dtype=torch.bool);q=torch.zeros(1,1)
            with torch.no_grad():
                a=model(x,mask,q)
                b=model(torch.nn.functional.pad(x,(0,0,0,17)),torch.nn.functional.pad(mask,(0,17)),q)
            torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)


if __name__=='__main__':unittest.main()
