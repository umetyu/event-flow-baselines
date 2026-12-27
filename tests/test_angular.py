import copy
from pathlib import Path
import unittest

import torch
import yaml

from experiments.matrix import build
from models.model import DepthAffineHead, EVFlowNet, relative_depth_flow


class AngularTest(unittest.TestCase):
    def setUp(self):
        self.z = torch.linspace(-2, 2, 35).reshape(1, 1, 5, 7)

    def flow(self, values, z=None):
        params = torch.tensor(values, dtype=torch.float32).view(1, 1, 2, 3)
        return relative_depth_flow(params, self.z if z is None else z, angular=True)

    def test_rotation_is_independent_of_depth(self):
        values = [.1, .2, .3, 0, 0, 0]
        f, rho = self.flow(values)
        other, _ = self.flow(values, -self.z)
        self.assertGreater(rho.std().item(), 0)
        torch.testing.assert_close(f, other)
        torch.testing.assert_close(f[0, :, 2, 3], torch.tensor([-.2, .1]))
        torch.testing.assert_close(f[0, :, -1, 0], torch.tensor([.1, .4]))

    def test_translation_is_depth_scaled(self):
        f, rho = self.flow([0, 0, 0, .3, -.2, 0])
        torch.testing.assert_close(f, torch.cat((-.3*rho, .2*rho), 1))
        torch.testing.assert_close(rho.mean(), torch.tensor(1.))
        radial, _ = self.flow([0, 0, 0, 0, 0, .5])
        torch.testing.assert_close(radial[0, :, 2, 3], torch.zeros(2))
        torch.testing.assert_close(radial[0, :, -1, -1], .5*rho[0, 0, -1, -1].expand(2))

    def test_flat_depth_is_affine(self):
        f, _ = self.flow([.1, .2, .3, .4, .5, .6], torch.zeros_like(self.z))
        # At unit depth u=.6x+.3y-.6 and v=-.3x+.6y-.4.
        a = torch.tensor([.6, .3, -.6, -.3, .6, -.4])
        ref, _ = relative_depth_flow(a, torch.zeros_like(self.z))
        torch.testing.assert_close(f, ref)

    def test_gradients_and_zero_initialization(self):
        head = DepthAffineHead(4, 1, angular=True)
        x = torch.ones(2, 4, 3, 5)
        z = self.z.repeat(2, 1, 1, 1).requires_grad_()
        flows, _, params = head(x, [z])
        self.assertEqual(params.numel(), 12)
        self.assertEqual(flows[0].count_nonzero().item(), 0)
        flows[0][:, :, -1, 0].sum().backward()
        self.assertGreater(head.fc.weight.grad.norm().item(), 0)
        with torch.no_grad():
            head.fc.bias.fill_(.2)
        flows, _, _ = head(x, [z])
        flows[0].square().mean().backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertGreater(z.grad.norm().item(), 0)
        with self.assertRaises(ValueError):
            DepthAffineHead(4, 1, separate_translation=True, angular=True)

    def test_s17_controls(self):
        configs = build()[0]
        for name in Path("angular2.txt").read_text().splitlines():
            cfg = copy.deepcopy(configs[name])
            self.assertEqual(cfg, yaml.safe_load(Path("configs/exp", name+".yml").read_text()))
            net = EVFlowNet(copy.deepcopy(cfg["model"]))
            self.assertTrue(net.affine.angular)
            self.assertIsNone(net.affine.translation)
            self.assertEqual(net.affine.fc.out_features, 6)
            cfg["experiment"] = "step17"
            cfg["model"]["depth_composition"] = "legacy"
            self.assertEqual(cfg, configs[name.replace("s18_", "s17_").replace("-angular_", "-tied_")])
