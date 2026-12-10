import unittest
import numpy as np
from .strong_readout_search import ARMS,CONFIGS,build_model,select_configs

class StrongSearchTests(unittest.TestCase):
    def test_selection_validation_only(self):
        rows=[dict(arm=a,config=c,validation={'macro_f1':i/20},test={'macro_f1':1-i/20}) for a in ARMS for i,c in enumerate(CONFIGS)]
        chosen=select_configs([{'runs':rows[::2]},{'runs':rows[1::2]}])
        self.assertTrue(all(c['name']=='w48do' for c in chosen.values()))
        with self.assertRaises(ValueError):select_configs([{'runs':rows[:-1]}])

    def test_models_shapes_backward_capacity(self):
        try:import torch
        except ImportError:self.skipTest('Torch unavailable')
        torch.set_num_threads(2)
        x=torch.randn(4,50,61);mask=torch.ones(4,50,dtype=torch.bool);q=torch.randn(4,7680)
        for config in CONFIGS:
            counts={}
            for arm in ARMS:
                model=build_model(arm,config);out=model(x,mask,q)
                self.assertEqual(tuple(out.shape),(4,7));self.assertTrue(torch.isfinite(out).all())
                out.square().mean().backward()
                self.assertTrue(all(p.grad is not None for p in model.parameters()))
                counts[arm]=sum(p.numel() for p in model.parameters())
            self.assertLess(abs(counts['fusion']-counts['raw_plus_raw_mlp'])/counts['fusion'],.002)

if __name__=='__main__':unittest.main()
