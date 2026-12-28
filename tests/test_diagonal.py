import unittest
from pathlib import Path

import torch
import yaml

from experiments.matrix import build
from models.lateral import LateralPairs


def layer(rule):
    return LateralPairs([.005, .02, .08], 4, rule)


class DiagonalTest(unittest.TestCase):
    def test_control(self):
        cfg = build()[0]
        name = Path("diagonal.txt").read_text().strip()
        run = cfg[name]
        self.assertEqual(run, yaml.safe_load(Path("configs/exp", name+".yml").read_text()))
        run["experiment"] = "step14"
        run["model"]["trace_fusion"]["lateral"] = "pixel"
        self.assertEqual(run, cfg["s14_02_evflownet-multi-pixel_w1000_seed0"])

    def test_independent_scales_and_reset(self):
        x = torch.zeros(2, 4, 6, 3, 3)
        x[0, 1:3, 4, 1, 1] = 1
        diagonal = layer("diagonal")
        y = diagonal(x)
        self.assertEqual(y.shape, (2, 12, 3, 3))
        torch.testing.assert_close(y[:, :6], x[:, -1])
        # tanh(log(2)) = 0.6 on the rise and -0.6 on the fall.
        self.assertAlmostEqual(y[0, 10, 1, 1].item(), 2 * 0.6**2 / 4)
        self.assertEqual(y[:, 6:].count_nonzero().item(), 1)
        self.assertEqual(layer("pixel")(x)[:, 6:].count_nonzero().item(), 0)
        self.assertEqual(diagonal(torch.zeros_like(x)).count_nonzero().item(), 0)

    def test_equal_scales_match_pixel(self):
        torch.manual_seed(0)
        x = torch.rand(2, 4, 2, 3, 4).repeat_interleave(3, dim=2)
        torch.testing.assert_close(layer("diagonal")(x), layer("pixel")(x))
