import copy
import unittest
from pathlib import Path

import torch
import yaml

from experiments.matrix import build
from models.model import EVFlowNet


class AffineBothTest(unittest.TestCase):
    def test_matched_config(self):
        configs = build()[0]
        name, = Path("affine_both.txt").read_text().splitlines()
        self.assertEqual([k for k in configs if k.startswith("s25_")], [name])
        ref = copy.deepcopy(configs[Path("affine_retry.txt").read_text().splitlines()[0]])
        ref["experiment"] = "step25"
        ref["model"]["leaky_affine_output"] = "all"
        self.assertEqual(yaml.safe_load(Path("configs/exp", name+".yml").read_text()), ref)
        self.assertEqual(configs[name], ref)

    def test_two_negative_residual_sums(self):
        cfg = build()[0][Path("affine_both.txt").read_text().strip()]
        net = EVFlowNet(copy.deepcopy(cfg["model"]))
        blocks = net.multires_unet.resblocks
        self.assertEqual(len(blocks), 2)
        x = torch.full((2, net.affine.fc.in_features, 2, 2), -1., requires_grad=True)
        x.detach()[1].fill_(-2.)
        y = x
        for block in blocks:
            self.assertTrue(block.leaky_output)
            self.assertIs(block.activation, torch.relu)
            for p in block.parameters():
                p.detach().zero_()
            y, _ = block(y)
        torch.testing.assert_close(y, x * 0.0001)
        self.assertFalse(torch.equal(y[0], y[1]))
        y.sum().backward()
        torch.testing.assert_close(x.grad, torch.full_like(x, 0.0001))
