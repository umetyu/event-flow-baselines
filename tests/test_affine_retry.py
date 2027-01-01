import copy
import unittest
from pathlib import Path

import torch
import yaml

from experiments.matrix import build
from models.model import EVFlowNet
from models.affine_meter import AffineMeter


class AffineRetryTest(unittest.TestCase):
    def test_control_and_negative_gradient(self):
        configs = build()[0]
        names = Path("affine_retry.txt").read_text().splitlines()
        self.assertEqual(names, sorted(k for k in configs if k.startswith("s24_")))
        self.assertEqual(len(names), 2)
        for name, orig in zip(names, Path("motion5.txt").read_text().splitlines()[1:3]):
            cfg = yaml.safe_load(Path("configs/exp", name + ".yml").read_text())
            self.assertEqual(cfg, configs[name])
            ref = copy.deepcopy(configs[orig])
            ref["model"]["leaky_affine_output"] = True
            ref["experiment"] = "step24"
            self.assertEqual(cfg, ref)
            for n, slope in [(orig, 0.), (name, .01)]:
                net = EVFlowNet(copy.deepcopy(configs[n]["model"]))
                self.assertFalse(getattr(net.multires_unet.resblocks[0], "leaky_output", False))
                block = net.multires_unet.resblocks[-1]
                for p in block.parameters():
                    p.detach().zero_()
                x = torch.full((1, net.affine.fc.in_features, 2, 2), -1., requires_grad=True)
                y, _ = block(x)
                y.sum().backward()
                torch.testing.assert_close(y, torch.full_like(y, -slope))
                torch.testing.assert_close(x.grad, torch.full_like(x, slope))

    def test_meter(self):
        cfg = build()[0][Path("affine_retry.txt").read_text().splitlines()[0]]
        net = EVFlowNet(copy.deepcopy(cfg["model"]))
        net(torch.rand(2, 4, 6, 32, 32), torch.ones(2, 2, 32, 32))
        net.affine.fc(net.multires_unet.bottleneck.mean((2, 3))).sum().backward()
        meter = AffineMeter()
        self.assertEqual(meter.observe(net).item(), 0.)
        self.assertEqual(meter.total[1].item(), 1.)
        meter.flush(None, "test", 1)
        self.assertEqual(meter.steps, 0)
