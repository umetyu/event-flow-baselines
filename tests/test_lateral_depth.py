import unittest
from pathlib import Path

import torch
import yaml

from experiments.matrix import build
from models.lateral import LateralPairs
from models.model import relative_depth_flow, smooth_logits


def pairs(rule):
    return LateralPairs([.005, .02, .08], 4, rule)


class LateralTest(unittest.TestCase):
    def test_generated(self):
        configs = build()[0]
        names = Path('lateral10.txt').read_text().splitlines()
        self.assertEqual(len(set(names)), 10)
        for name in names:
            cfg = configs[name]
            self.assertEqual(yaml.safe_load(Path('configs/exp', name+'.yml').read_text()), cfg)
            self.assertEqual(cfg['checkpoints']['epochs'], [19, 49, 99, 149, 199])
            model = cfg['model']
            if model['encoding'] == 'ts':
                self.assertTrue(model['ts_accumulate'])
                self.assertFalse(model['ts_memory'])
            self.assertNotIn('depth_tv_weight', cfg['loss'])

    def test_sign_and_order(self):
        x = torch.zeros(1, 4, 6, 3, 3)
        x[:, 0, 0] = 1
        x[:, 1:, 2] = 1
        x[:, :, 3:5] = 1
        y = pairs('pixel')(x)
        expected = torch.tensor(.6**2/4)
        torch.testing.assert_close(y[0, 7, 1, 1], -expected)
        torch.testing.assert_close(y[0, 9, 1, 1], expected)
        self.assertEqual(y[:, [6, 8, 10, 11]].count_nonzero(), 0)
        self.assertEqual(pairs('static')(x)[:, 7].count_nonzero(), 0)

    def test_space_and_reset(self):
        x = torch.zeros(2, 4, 6, 7, 7)
        x[0, :, 0, 2, 0] = x[0, :, 2, 2, 1] = 1
        for rule in ('static', 'pixel', 'spatial', 'oja'):
            mod = pairs(rule)
            y = mod(x)
            self.assertEqual(y.shape, (2, 12, 7, 7))
            torch.testing.assert_close(y[:, :6], x[:, -1])
            self.assertEqual(y[1].count_nonzero(), 0)
            self.assertEqual(y[:, 9:].count_nonzero(), 0)
            self.assertEqual(y[..., -1].count_nonzero(), 0)
            self.assertEqual(bool(y[0, 7, 2, 0] > 0), rule in ('spatial', 'oja'))
            self.assertEqual(mod(torch.zeros_like(x)).count_nonzero(), 0)
            torch.testing.assert_close(y, mod(x))
            self.assertTrue(y[:, 6:].abs().max() <= 1)

    def test_centered(self):
        p, t = torch.randn(2, 6), torch.randn(2, 3)
        z = torch.zeros(2, 1, 8, 8, requires_grad=True)
        base, _ = relative_depth_flow(p, z)
        flat, _ = relative_depth_flow(p, z, t, centered=True)
        torch.testing.assert_close(flat, base)
        seeded, _ = relative_depth_flow(p, z, t*0, centered=True)
        self.assertGreater(torch.autograd.grad(seeded[0, 0, 1, 1], z)[0].norm(), 0)
        z = torch.randn_like(z)
        torch.testing.assert_close(relative_depth_flow(p, z, t*0, centered=True)[0],
                                   relative_depth_flow(p, z)[0])
        t.requires_grad_()
        field, rho = relative_depth_flow(p, z, t, centered=True)
        self.assertGreater(torch.autograd.grad(field.square().sum(), t)[0].norm(), 0)
        torch.testing.assert_close(rho.mean((2, 3)), torch.ones(2, 1))

    def test_smoothing(self):
        x = torch.ones(1, 1, 8, 8)
        x[:, :, 1::2] *= -1
        self.assertEqual(smooth_logits(x, 4).count_nonzero(), 0)
        torch.testing.assert_close(smooth_logits(x.abs(), 4), x.abs())
