import unittest
from pathlib import Path

import torch
import yaml

from experiments.matrix import build
from models.lateral import LateralPairs


def layer(rule):
    return LateralPairs([.005, .02, .08], 4, rule)


class ConvOjaTest(unittest.TestCase):
    def test_control(self):
        cfg = build()[0]
        name = Path("conv_oja.txt").read_text().strip()
        run = cfg[name]
        self.assertEqual(run, yaml.safe_load(Path("configs/exp", name+".yml").read_text()))
        run["experiment"] = "step14"
        run["model"]["trace_fusion"]["lateral"] = "oja"
        self.assertEqual(run, cfg["s14_04_evflownet-multi-oja_w1000_seed0"])

    def test_initial_equivalence_and_gradients(self):
        torch.manual_seed(13)
        x = torch.rand(2, 4, 6, 5, 7)
        before = torch.get_rng_state()
        conv = layer("conv_oja")
        self.assertTrue(torch.equal(torch.get_rng_state(), before))
        self.assertEqual(sum(p.numel() for p in conv.parameters()), 27)
        out = conv(x)
        torch.testing.assert_close(out, layer("oja")(x), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(out[:, :6], x[:, -1])
        out[:, 6:].square().mean().backward()
        g = conv.spatial_kernel.grad
        self.assertTrue(torch.isfinite(g).all())
        self.assertTrue((g.flatten(1).norm(dim=1) > 0).all())
        torch.optim.Adam(conv.parameters(), lr=2e-4).step()
        with torch.no_grad():
            new = conv(x)
            self.assertFalse(torch.allclose(out[:, 6:], new[:, 6:]))
            torch.testing.assert_close(new, torch.cat([conv(b[None]) for b in x]))
            self.assertEqual(conv(torch.zeros_like(x)).count_nonzero().item(), 0)
            restored = layer("conv_oja")
            restored.load_state_dict(conv.state_dict(), strict=True)
            torch.testing.assert_close(restored(x), new)

    def test_spatial_activation_and_polarity(self):
        conv = layer("conv_oja")
        x = torch.zeros(1, 4, 6, 5, 5)
        x[0, :, 0, 2, 1] = 1
        x[0, :, 2, 2, 3] = 1
        with torch.no_grad():
            conv.spatial_kernel.zero_()
            conv.spatial_kernel[0, 0, 1, 0] = 1
            conv.spatial_kernel[2, 0, 1, 2] = 1
            maps = conv(x)[:, 6:]
            self.assertGreater(maps[0, 1, 2, 2].item(), 0)
            self.assertEqual(maps.count_nonzero().item(), 1)
            conv.spatial_kernel[2].zero_()
            self.assertEqual(conv(x)[:, 6:].count_nonzero().item(), 0)

    def test_updates_drive_subsequent_activations(self):
        conv = layer("conv_oja")
        x = torch.tensor([[0.8, 0.3, 0.1], [0.1, 0.7, -0.2],
                          [0.5, -0.2, 0.4], [0.2, 0.3, 0.6]])
        w = torch.eye(3)
        for pre in x:
            post = torch.tanh(w @ pre)
            w = w + torch.outer(post, pre) / 4
            w = w / w.norm(dim=1, keepdim=True)
        expected = ((w + w.T) / 2)[[0, 0, 1], [1, 2, 2]]
        actual = conv.nonlinear(x.reshape(1, 4, 1, 3, 1, 1)).flatten()
        torch.testing.assert_close(actual, expected)
