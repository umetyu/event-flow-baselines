import unittest
from pathlib import Path

import torch
import yaml

from experiments.matrix import build
from models.lateral import LateralPairs


def layer(rule):
    return LateralPairs([.005, .02, .08], 4, rule)


class PixelOjaTest(unittest.TestCase):
    def test_control(self):
        cfg = build()[0]
        name = Path("pixel_oja.txt").read_text().strip()
        run = cfg[name]
        self.assertEqual(run, yaml.safe_load(Path("configs/exp", name+".yml").read_text()))
        run["experiment"] = "step14"
        run["model"]["trace_fusion"]["lateral"] = "oja"
        self.assertEqual(run, cfg["s14_04_evflownet-multi-oja_w1000_seed0"])

    def test_locality_and_reset(self):
        x = torch.zeros(2, 4, 6, 5, 5)
        x[0, :, :2, 2, 2] = 1
        local = layer("pixel_oja")
        local.monitor = True
        y = local(x)
        torch.testing.assert_close(y[:, :6], x[:, -1])
        self.assertGreater(y[0, 6, 2, 2].item(), 0)
        self.assertEqual(y[:, 6:].count_nonzero().item(), 1)
        self.assertGreater(layer("oja")(x)[0, 6, 2, 1].item(), 0)
        counts = local.take_counts()
        self.assertGreater(counts[0], 0)
        self.assertEqual(counts[-1], 0)
        self.assertEqual(local(torch.zeros_like(x)).count_nonzero().item(), 0)

    def test_uniform_neighborhood_and_independent_pixels(self):
        torch.manual_seed(42)
        x = torch.rand(2, 4, 6, 4, 5)
        local = layer("pixel_oja")
        reference = layer("oja")
        z = x[:, :, :, :1, :1].expand_as(x)
        torch.testing.assert_close(local(z), reference(z))
        independent = x.permute(0, 3, 4, 1, 2).reshape(-1, 4, 6, 1, 1)
        expected = reference(independent).reshape(2, 4, 5, 12).permute(0, 3, 1, 2)
        torch.testing.assert_close(local(x), expected)
        self.assertFalse(torch.allclose(local(x), layer("pixel")(x)))
