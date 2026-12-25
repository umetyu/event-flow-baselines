import copy
from pathlib import Path
import unittest

import torch
import yaml

from experiments.matrix import build
from loss.depth_tv import depth_tv, window_tv


class TestTV(unittest.TestCase):
    def test_constant(self):
        rho = torch.ones(2,1,4,6,requires_grad=True)
        value = depth_tv(rho)
        self.assertEqual(value.item(),0)
        value.backward()
        self.assertFalse(rho.grad.any())

    def test_space_time_and_batch(self):
        rho = torch.tensor([[[[1.,2.,4.],[1.,0.,3.]]]],requires_grad=True)
        tv = depth_tv(rho)
        self.assertAlmostEqual(tv.item(),10/6,places=6)
        other = torch.ones_like(rho,requires_grad=True)
        loss = window_tv([tv,depth_tv(other)])
        self.assertEqual(loss.item(),tv.item()/2)
        self.assertEqual(depth_tv(rho.repeat(2,1,1,1)).item(),2*tv.item())
        loss.backward()
        self.assertTrue(rho.grad.any())
        self.assertFalse(other.grad.any())

    def test_s12_controls(self):
        configs,_=build()
        names=Path("tv2.txt").read_text().splitlines()
        self.assertEqual(len(names),2)
        for n in names:
            cfg=copy.deepcopy(configs[n])
            self.assertEqual(yaml.safe_load(Path('configs/exp',n+'.yml').read_text()),cfg)
            self.assertGreater(cfg['loss'].pop('depth_tv_weight'),0)
            cfg['experiment']='step12'
            old=n.replace('s13_','s12_').replace('-tv_', '-separate_')
            self.assertEqual(cfg,yaml.safe_load(Path('configs/exp',old+'.yml').read_text()))
