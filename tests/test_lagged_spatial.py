"""Tests for one-snapshot-delayed spatial Hebbian coupling."""
import unittest

import torch
import yaml

from experiments.matrix import build
from models.model import EVFlowNet
from models.trace_fusion import TraceFusion
from tests.test_trace_fusion import DEV, NAMES, path

NAME = "s9_evflownet-tsvm-hebb-lagged-spatial_w1000_seed0"


class TestLaggedSpatial(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.front = TraceFusion(3, True, lagged_spatial=True).to(DEV)

    def test_config_and_encoder(self):
        cfg = yaml.safe_load(path(NAME).read_text())
        self.assertEqual(cfg, build()[0][NAME])
        model = EVFlowNet(cfg["model"].copy()).to(DEV)
        self.assertEqual(model.multires_unet.num_bins, 2)
        self.assertEqual(sum(p.numel() for p in model.hebbian.parameters()), 31)
        self.assertTrue(cfg["model"]["trace_fusion"].pop("lagged_spatial"))
        self.assertEqual(cfg, yaml.safe_load(path(NAMES[1]).read_text()))

    def test_initial_match_and_gradients(self):
        f = self.front
        x = torch.rand(2, 4, 6, 11, 9, device=DEV)
        baseline = TraceFusion(3, True).to(DEV)
        torch.testing.assert_close(f(x), baseline(x), rtol=0, atol=0)
        opt = torch.optim.Adam(f.parameters(), lr=2e-4)
        f(x).mean().backward()
        self.assertTrue((f.spatial_alpha.grad.abs() > 0).all())
        opt.step()
        opt.zero_grad()
        f(x).mean().backward()
        for p in f.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().max().item(),0.)
        f.eval()
        with torch.no_grad():
            y = f(x)
            f(torch.rand_like(x))
            torch.testing.assert_close(f(x[:1]), y[:1])
            self.assertFalse(f(torch.zeros_like(x)).any())
            clone = TraceFusion(3, True, lagged_spatial=True).to(DEV)
            clone.load_state_dict(f.state_dict(), strict=True)
            torch.testing.assert_close(clone(x), y)
            x[:,:,3:] = 0
            torch.testing.assert_close(f(x)[:,0], y[:,0])
            self.assertFalse(f(x)[:,1].any())

    def test_lag_direction_and_read_before_write(self):
        # At snapshot 2 the target fires. Snapshot 1 can write the trace,
        # snapshot 3 reads it out at step 4. Simultaneous-only or reversed
        # activity must not be mistaken for the same causal pair.
        f = self.front.eval()
        with torch.no_grad():
            for j,(dy,dx) in enumerate(f.offsets):
                f.spatial_alpha.zero_()
                f.spatial_alpha[0,j] = 1.
                x = torch.zeros(5,4,6,7,7,device=DEV)
                x[:,1,0,3,3] = 1.
                x[:,2,0,3+dy,3+dx] = 1.
                x[0,0,0,3+dy,3+dx] = 1.  # correct
                x[1,0,0,3-dy,3-dx] = 1.  # opposite
                x[2,1,0,3+dy,3+dx] = 1.  # simultaneous
                x[3,0,3,3+dy,3+dx] = 1.  # other polarity
                x[4,3,0,3+dy,3+dx] = 1.  # future
                y = f(x)[:,0,3,3]
                eta = f.eta_logit.sigmoid()
                expected = torch.zeros_like(y)
                expected[0] = torch.tanh((1-eta)*eta*torch.tanh(f.w[0,0,0]))
                torch.testing.assert_close(y, expected, rtol=1e-5, atol=1e-7)

    def test_boundary_and_reference(self):
        # Explicit scalar reference for an interior pixel and the image corners.
        f = self.front
        with torch.no_grad():
            f.alpha.uniform_(-0.4,0.4)
            f.spatial_alpha.uniform_(-0.6,0.6)
            x = torch.rand(1,4,6,5,7,device=DEV)
            y = f(x)[0,0].cpu()
            frames=x[0,:,:3].cpu()
            eta=f.eta_logit.sigmoid().cpu()
            for r,c in ((0,0),(4,6),(2,3)):
                h=torch.zeros(3)
                s=torch.zeros(3,8)
                for t in range(4):
                    curr=frames[t,:,r,c]
                    prev=torch.zeros(3,8)
                    for j,(dy,dx) in enumerate(f.offsets):
                        if t and 0<=r+dy<5 and 0<=c+dx<7:
                            prev[:,j]=frames[t-1,:,r+dy,c+dx]
                    z=((f.w.cpu().flatten()+f.alpha.cpu().flatten()*h)*curr).sum()
                    out=torch.tanh(z+(f.spatial_alpha.cpu().reshape(3,8)*s*prev).sum())
                    h=(1-eta)*h+eta*curr*out
                    s=(1-eta)*s+eta*prev*out
                torch.testing.assert_close(y[r,c],out,atol=1e-6,rtol=1e-5)
