from pathlib import Path
import unittest

import torch
import yaml

from experiments.matrix import build
from tests.test_conv_oja import layer


class ConvPairTest(unittest.TestCase):
    def test_control(self):
        configs = build()[0]
        name = Path('conv_pair.txt').read_text().strip()
        actual = yaml.safe_load(Path('configs/exp', name+'.yml').read_text())
        self.assertEqual(actual, configs[name])
        actual['experiment'] = 'step21'
        actual['model']['trace_fusion']['lateral'] = 'conv_oja'
        self.assertEqual(actual, configs[Path('conv_oja.txt').read_text().strip()])

    def test_filter_and_gradients(self):
        m = layer('conv_pair')
        self.assertEqual(sum(p.numel() for p in m.parameters()), 27)
        x = torch.rand(2, 4, 6, 5, 7)
        m.monitor = True
        y = m(x)
        active, _, _, nonfinite = m.take_counts()
        self.assertEqual(nonfinite, 0)
        self.assertGreater(active, 0)
        self.assertLessEqual(active, x.numel())
        torch.testing.assert_close(y, layer('spatial')(x), atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(y[:, :6], x[:, -1])
        y[:, 6:].square().mean().backward()
        grad = m.spatial_kernel.grad
        self.assertTrue(torch.isfinite(grad).all() and (grad.flatten(1).norm(dim=1) > 0).all())
        torch.optim.Adam(m.parameters(), lr=2e-4).step()
        self.assertFalse(torch.allclose(m(x), y))
        self.assertEqual(m(torch.zeros_like(x)).count_nonzero().item(), 0)

    def test_pair_formula_without_feedback(self):
        m = layer('conv_pair')
        with torch.no_grad():
            m.spatial_kernel.zero_()
            m.spatial_kernel[:, 0, 1, 1] = 1
        x = torch.rand(1, 4, 6, 3, 3)
        x[:, :, 3:] = 0
        a = x[0, :, :3, 1, 1].log1p()
        u, v, w = torch.diff(a, dim=0, prepend=torch.zeros_like(a[:1])).tanh().T
        expected = torch.stack([u*v, u*w, v*w]).mean(1)
        actual = m(x)
        torch.testing.assert_close(actual[0, 6:9, 1, 1], expected)
        self.assertEqual(actual[:, 9:].count_nonzero().item(), 0)
