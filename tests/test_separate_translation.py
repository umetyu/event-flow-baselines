"""Analytical motion tests and synthetic training smoke tests, no sensor data required."""
import copy
from pathlib import Path
import unittest

import torch
import yaml

from experiments.matrix import build
from loss.flow import EventWarping
from models.model import EVFlowNet, relative_depth_flow


class TestSeparateTranslation(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.x = torch.linspace(-1, 1, 7)[None, None, None, :]
        self.y = torch.linspace(-1, 1, 5)[None, None, :, None]
        self.z = torch.randn(2, 1, 5, 7)
        self.affine = torch.tensor([0., -.4, .25, .4, 0., -.2]).repeat(2, 1)

    def test_depth_independent_roll_and_offset(self):
        flow, rho = relative_depth_flow(self.affine, self.z, torch.zeros(2, 3))
        self.assertGreater(float(rho.std()), 0)
        torch.testing.assert_close(flow[:, :1], (.25-.4*self.y).expand_as(rho))
        torch.testing.assert_close(flow[:, 1:], (.4*self.x-.2).expand_as(rho))

    def test_lateral_and_forward_parallax(self):
        t = torch.tensor([[.3, -.2, 0.], [0., 0., .4]])
        flow, rho = relative_depth_flow(torch.zeros_like(self.affine), self.z, t)
        torch.testing.assert_close(rho.mean((2,3)), torch.ones(2,1))
        torch.testing.assert_close(flow[0,0], -.3*rho[0,0])
        torch.testing.assert_close(flow[0,1], .2*rho[0,0])
        torch.testing.assert_close(flow[1:,:1], .4*self.x*rho[1:])
        torch.testing.assert_close(flow[1:,1:], .4*self.y*rho[1:])

    def test_legacy_is_a_special_case(self):
        a = torch.randn(2,6)
        b = a.clone()
        r = (a[:,0]+a[:,4])/2
        b[:,0] -= r
        b[:,4] -= r
        b[:,2] = b[:,5] = 0
        t = torch.stack([-a[:,2],-a[:,5],r],dim=1)
        orig, _ = relative_depth_flow(a, self.z)
        new, _ = relative_depth_flow(b, self.z, t)
        torch.testing.assert_close(orig, new)

    def test_training(self):
        configs, _ = build()
        names = [n for n in configs if n.startswith("s12_")]
        self.assertEqual(len(names), 2)
        for name in names:
            with self.subTest(name=name):
                cfg = configs[name]
                self.assertEqual(yaml.safe_load((Path("configs/exp")/(name+".yml")).read_text()), cfg)
                old = configs[name.replace("s12_", "s11_").replace("-separate_", "-gn0_")]
                comparison = copy.deepcopy(cfg)
                comparison['experiment'] = old['experiment']
                self.assertEqual(comparison['model'].pop('depth_composition'), 'separate_translation')
                self.assertEqual(comparison, old)
                self._run_model(cfg, old)

    def _run_model(self, cfg, old):
        def make(c):
            torch.manual_seed(1)
            return EVFlowNet(copy.deepcopy(c['model']))
        legacy = make(old)
        net = make(cfg)
        self.assertIsNone(legacy.affine.translation)
        for key, value in legacy.state_dict().items():
            torch.testing.assert_close(net.state_dict()[key], value, rtol=0, atol=0)
        del legacy
        opt = torch.optim.Adam(net.parameters(), lr=cfg['optimizer']['lr'])
        h, w = cfg['loader']['resolution']
        def inputs(h,w):
            dims=(4,6) if 'trace_fusion' in cfg['model'] else (2,)
            return torch.rand(1,*dims,h,w)
        for step in range(2):
            opt.zero_grad()
            loss_fn = EventWarping(cfg, torch.device('cpu'))
            for _ in range(2):
                out = net(inputs(h,w), None)
                event = torch.rand(1,1000,4)
                event[:,:,0] = torch.linspace(0,1,1000)
                event[:,:,1:3] = (event[:,:,1:3]*(h-4)).floor()+2
                event[:,:,3] = event[:,:,3].round()*2-1
                pol = torch.stack([event[:,:,3]>0,event[:,:,3]<0],-1).float()
                mask = torch.zeros(1,1,h,w)
                mask[0,0,event[0,:,1].long(),event[0,:,2].long()] = 1
                loss_fn.event_flow_association(out['flow'],event,pol,mask)
            loss = loss_fn()
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            for layer in (net.affine.fc, net.affine.translation):
                self.assertTrue(torch.isfinite(layer.weight.grad).all())
                self.assertGreater(layer.weight.grad.norm().item(), 0.)
            if step==0:
                self.assertEqual(out['flow'][-1].count_nonzero().item(),0)
            else:
                for head in net.multires_unet.preds:
                    g = head[1].conv2d.weight.grad
                    self.assertTrue(torch.isfinite(g).all())
                    self.assertGreater(g.norm().item(),0.)
            torch.nn.utils.clip_grad_norm_(net.parameters(), cfg['loss']['clip_grad'])
            opt.step()
        restored = make(cfg).eval()
        restored.load_state_dict(net.state_dict(), strict=True)
        with torch.no_grad():
            out = restored(inputs(256,256),None)
            self.assertTrue(all(f.shape==(1,2,256,256) and torch.isfinite(f).all() for f in out['flow']))
            rho = out['relative_inverse_depth']
            self.assertEqual(rho.shape,(1,1,256,256))
            self.assertGreater(float(rho.std()),0.)
            torch.testing.assert_close(rho.mean(),torch.tensor(1.))


if __name__ == '__main__':
    unittest.main()
