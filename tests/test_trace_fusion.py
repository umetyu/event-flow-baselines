"""Unit tests plus an opt-in Kuma integration test using the actual loss and MVSEC."""
import copy
import os
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from configs.parser import YAMLParser
from dataloader.h5 import H5Loader, prefix_surfaces
from experiments.matrix import build
from models.trace_fusion import TraceFusion
from models.model import EVFlowNet
from utils.utils import model_input

NAMES = ["s9_evflownet-tsvm-learnable-mixing_w1000_seed0","s9_evflownet-tsvm-differentiable-hebbian_w1000_seed0"]
DEV = torch.device(os.environ.get("TRACE_DEVICE", "cpu"))


def path(name):
    return Path("configs/exp") / (name + ".yml")


class TestTrace(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_pair(self):
        cfg = [yaml.safe_load(path(n).read_text()) for n in NAMES]
        train, _ = build()
        for n, c in zip(NAMES, cfg):
            self.assertEqual(c, train[n])
        self.assertFalse(cfg[0]["model"]["trace_fusion"]["plastic"])
        cfg[0]["model"]["trace_fusion"]["plastic"] = True
        self.assertEqual(*cfg)
        cfg[0]["model"].pop("trace_fusion")
        cfg[0]["experiment"] = "step6"
        self.assertEqual(cfg[0], train["s6_evflownet-tsvm_w1000_seed0"])

    def test_prefixes(self):
        cfg = yaml.safe_load(path(NAMES[0]).read_text())
        cfg["loader"].update(resolution=[8, 12], batch_size=1)
        # Repeated addresses, opposite polarities, nonuniform time, uneven splits.
        loader = H5Loader.__new__(H5Loader)
        from dataloader.base import BaseDataLoader
        BaseDataLoader.__init__(loader, cfg, 6)
        for n in (0, 2, 17, 1000, 4389):
            x, y = torch.randint(12,(n,)), torch.randint(8,(n,))
            p = 2*torch.randint(2,(n,))-1
            t = np.linspace(0, 0.3, n)**2
            a = prefix_surfaces(x, y, t, p, [8, 12], loader.ts_taus, 4)
            for k in (1, 2, 3):
                j = n*k//4
                ref = loader.create_ts_encoding(x[:j], y[:j], t[:j], p[:j], 0)
                torch.testing.assert_close(ref, a[k-1], rtol=0, atol=0)

    def test_causality_reset_and_gradients(self):
        x = torch.rand(2,4,6,11,9,device=DEV)
        fixed, plastic = (TraceFusion(3, q).to(DEV) for q in (False, True))
        self.assertEqual([sum(p.numel() for p in m.parameters()) for m in (fixed, plastic)], [3,7])
        torch.testing.assert_close(fixed(x), plastic(x), rtol=0, atol=0)
        optim = torch.optim.Adam(plastic.parameters(), lr=2e-4)
        plastic(x).mean().backward()
        self.assertGreater(plastic.alpha.grad.abs().min().item(), 0)
        optim.step()
        optim.zero_grad()
        plastic(x).mean().backward()
        for p in plastic.parameters():
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().min().item(), 0)
        plastic.eval()
        with torch.no_grad():
            plastic.alpha.fill_(0.3)
            out = plastic(x)
            empty = x.clone()
            empty[:,:3] = 0
            self.assertGreater((plastic(empty)-out).abs().max().item(), 0.001)
            torch.testing.assert_close(fixed(empty),fixed(x))
            torch.testing.assert_close(plastic(x[:1]),out[:1])
            x[:,:,3:] = 0
            y = plastic(x)
            self.assertFalse(y[:,1].any())
            torch.testing.assert_close(y[:,0],out[:,0])
            self.assertFalse(plastic(torch.zeros_like(x)).any())
            clone = TraceFusion(3, True).to(DEV)
            clone.load_state_dict(plastic.state_dict(), strict=True)
            torch.testing.assert_close(clone(x),y)

    def test_model(self):
        x = torch.rand(1,4,6,32,32,device=DEV)
        predictions = []
        for n in NAMES:
            torch.manual_seed(0)
            cfg = yaml.safe_load(path(n).read_text())
            model = EVFlowNet(cfg["model"].copy()).to(DEV)
            self.assertEqual(model.num_bins, 6)
            self.assertEqual(model.multires_unet.num_bins, 2)
            flow = model(x, x[:,-1,:2])["flow"][-1]
            self.assertTrue(torch.isfinite(flow).all())
            flow.square().mean().backward()
            self.assertIsNotNone(model.hebbian.w.grad)
            predictions.append(flow.detach())
        torch.testing.assert_close(*predictions)

    @unittest.skipUnless(os.environ.get("TRACE_REAL"), "Enable on Kuma with TRACE_REAL=1")
    def test_real_batch(self):
        from train_flow import build_validation_sets
        from loss.flow import EventWarping
        for n in NAMES + ["s9_evflownet-tsvm-hebb-lagged-spatial_w1000_seed0"]:
            cfg = YAMLParser(str(path(n))).config
            data = H5Loader(cfg,6)
            batches = iter(torch.utils.data.DataLoader(data, batch_size=8, collate_fn=data.custom_collate))
            model = EVFlowNet(cfg["model"].copy()).to(DEV)
            opt = torch.optim.Adam(model.parameters(), lr=cfg["optimizer"]["lr"])
            for step in range(2):
                loss_fn = EventWarping(cfg, DEV)
                for _ in range(10):
                    b = next(batches)
                    x = model_input(b, cfg["model"], DEV)
                    self.assertEqual(x.shape, (8,4,6,128,128))
                    self.assertTrue(torch.equal(x[:,-1], b["event_voxel"].to(DEV)))
                    flow = model(x,b["event_cnt"].to(DEV))["flow"]
                    loss_fn.event_flow_association(flow,b["event_list"].to(DEV),
                        b["event_list_pol_mask"].to(DEV),b["event_mask"].to(DEV))
                self.assertEqual(loss_fn.num_events,10000)
                loss = loss_fn()
                self.assertTrue(torch.isfinite(loss))
                loss.backward()
                grad = {k: v.grad.abs().max().item() for k,v in model.hebbian.named_parameters()}
                print(n,step,float(loss),grad,flush=True)
                for k, val in grad.items():
                    if step or k != "eta_logit":
                        self.assertTrue(np.isfinite(val) and val > 0)
                torch.nn.utils.clip_grad_norm_(model.parameters(),100.)
                opt.step()
                opt.zero_grad()
            model.eval()
            suite = next(c for key,_,c in build_validation_sets(cfg) if key == "aee_mvsec_dt1")
            val = H5Loader(suite,6)
            with torch.no_grad():
                b = val.custom_collate([val[0]])
                x = model_input(b,suite["model"],DEV)
                self.assertEqual(x.shape,(1,4,6,256,256))
                flow = model(x,b["event_cnt"].to(DEV))["flow"][-1]
                self.assertTrue(torch.isfinite(flow).all())
                print(n, "MVSEC dt1 OK", flush=True)
