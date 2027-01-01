import copy
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from dataloader.h5 import sum_surfaces
from experiments.matrix import build
from models.lateral import LateralPairs
from models.model import EVFlowNet, DepthAffineHead


class HebbPoolTest(unittest.TestCase):
    def test_eta(self):
        layer = LateralPairs([.005,.02,.08], 4, "conv_oja", eta=.5)
        inputs = torch.zeros(1,4,2,3,1,1)
        inputs[:,0] = 1
        q = .5 * torch.tanh(torch.tensor(1.))
        target = q / ((1+q)**2 + 2*q**2).sqrt()
        out = layer.nonlinear(inputs)
        torch.testing.assert_close(out, target.expand_as(out))

    def test_competition(self):
        layer = LateralPairs([.005,.02,.08], 4, "conv_oja", competition_beta=10.)
        maps = torch.zeros(1,2,3,2,2)
        maps[0,0,0,0,0] = 1
        maps[0,0,2,1,1] = 1
        weights = layer.competition(maps)
        torch.testing.assert_close(weights.sum(2), torch.full((1,2,2,2),3.))
        torch.testing.assert_close(weights[0,1], torch.ones_like(weights[0,1]))
        self.assertGreater(weights[0,0,0,0,0], weights[0,0,2,0,0])
        self.assertLess(weights[0,0,0,1,1], weights[0,0,2,1,1])
        x = torch.rand(2,4,6,5,7)
        y = layer(x)
        torch.testing.assert_close(y[:1],layer(x[:1]))
        y.square().mean().backward()
        self.assertTrue(torch.isfinite(layer.spatial_kernel.grad).all())

    def test_relative(self):
        one = torch.ones(4)
        def run(t):
            return sum_surfaces(one,one,np.asarray(t),one,(3,3),[.25,1.,4.],4,relative=True)
        y = run([0.,1.,2.,4.])
        torch.testing.assert_close(y,run([3.,5.,7.,11.]))
        self.assertAlmostEqual(y[1,0,1,1].item(),1+np.exp(-1),places=6)
        self.assertEqual(run([2.]*4)[-1,0,1,1].item(),4)

    def test_grids(self):
        z = torch.arange(64.).view(1,1,8,8)
        for grid in [1,2,4]:
            layer = DepthAffineHead(1,1,grid=grid)
            v = layer.pool_features(z)
            self.assertEqual(v.numel(),grid**2)
            if grid > 1:
                self.assertFalse(torch.equal(v,layer.pool_features(z.flip(-1))))
            self.assertEqual(layer.fc.out_features,6)
            self.assertEqual(layer.fc.in_features,grid**2)

    def test_runs(self):
        configs = build()[0]
        names = Path('hebb_pool.txt').read_text().splitlines()
        self.assertEqual(len(set(names)),5)
        for i,name in enumerate(names,1):
            cfg = yaml.safe_load(Path('configs/exp',name+'.yml').read_text())
            self.assertEqual(cfg,configs[name])
            ref = next(v for k,v in configs.items() if k.startswith('s21_01' if i<=3 else 's17_01'))
            comparison = copy.deepcopy(cfg)
            comparison['experiment']=ref['experiment']
            m=comparison['model']
            if i==1:
                self.assertEqual(m['trace_fusion'].pop('eta'),.5)
            elif i==2:
                self.assertEqual(m['trace_fusion'].pop('competition_beta'),10.)
            elif i==3:
                self.assertEqual((m['ts_mode'],m['ts_taus']),('rel',[.25,1.,4.]))
                m.update(ts_mode='exp',ts_taus=[.005,.02,.08])
            else:
                self.assertEqual(m.pop('affine_grid'),2 if i==4 else 4)
            self.assertEqual(comparison,ref)
            net=EVFlowNet(cfg['model'].copy()).eval()
            with torch.no_grad():
                x = torch.rand(1,4,6,64,64) if i<=3 else torch.rand(1,5,64,64)
                out=net(x,torch.ones(1,2,64,64))
                self.assertTrue(torch.isfinite(out['flow'][-1]).all())
                if i>3:
                    self.assertEqual(net.affine.grid,2 if i==4 else 4)
                    torch.testing.assert_close(out['relative_inverse_depth'].mean(),torch.tensor(1.))
            del net
