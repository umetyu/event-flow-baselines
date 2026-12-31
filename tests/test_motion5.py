import copy
import unittest
from pathlib import Path

import torch
import yaml

from experiments.matrix import build
from models.model import EVFlowNet


class MotionComparison(unittest.TestCase):
    @torch.no_grad()
    def test_motion_heads(self):
        configs = build()[0]
        names = Path("motion5.txt").read_text().splitlines()
        self.assertEqual(sorted(names), sorted(n for n in configs if n.startswith("s23_")))
        self.assertEqual(len(names), 5)
        for i, (name, source) in enumerate(zip(names, ("s21_01", "s21_01", "s10_09", "s10_07", "s10_07")), 1):
            with self.subTest(run=name):
                cfg = yaml.safe_load(Path("configs/exp", name + ".yml").read_text())
                self.assertEqual(cfg, configs[name])
                control, = Path("configs/exp").glob(source + "_*.yml")
                ref = yaml.safe_load(control.read_text())
                ref["experiment"] = "step23"
                ref["checkpoints"]["epochs"] = [19, 49, 99, 149, 199]
                depth = i in (1, 4)
                ref["model"].update(flow_head="affine_depth" if depth else "affine", affine_k=1)
                if depth:
                    ref["model"].update(depth_gn_zero=True, depth_composition="legacy")
                self.assertEqual(cfg, ref)
                net = EVFlowNet(copy.deepcopy(cfg["model"])).eval()
                self.assertEqual(net.affine.fc.out_features, 6)
                shape = (1, 4, 6, 32, 32) if "trace_fusion" in cfg["model"] else (1, 6, 32, 32)
                out = net(torch.rand(shape), torch.ones(1, 2, 32, 32))
                self.assertEqual(out["flow"][-1].shape, (1, 2, 32, 32))
                self.assertEqual("relative_inverse_depth" in out, depth)
                if depth:
                    self.assertIsNone(net.affine.translation)
                    rho = out["relative_inverse_depth"]
                    torch.testing.assert_close(rho, torch.ones_like(rho))
