"""Global mixing uses the current window, independently for each sample."""
import copy
import unittest

import torch

from experiments.matrix import build
from tests.test_pixelwise import DEVICE, layer, surface


class TestGlobalAdaptive(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.h = layer("global-adaptive").eval()
        self.h.weight[self.h.allowed] = 0.35  # partial warm-up, row mass 0.7

    def test_global_reference(self):
        # Independent computation over flattened polarity and spatial axes.
        x = surface(3, 11)
        x[-1].zero_()
        h = self.h
        prior = h.weight[:, :, 1, 1]
        planes = x.reshape(3, 2, 3, 11, 11)
        pre = planes.transpose(1, 2).flatten(2)
        mass = prior.sum(1)[:, None]
        post = pre + h.mix * (prior @ pre - mass * pre)
        sim = torch.nn.functional.normalize(post, dim=-1) @ torch.nn.functional.normalize(pre, dim=-1).transpose(1, 2)
        scores = prior * sim
        ref = scores / scores.sum(-1, keepdim=True).clamp_min(1e-8) * mass
        ref[-1] = prior
        weights = h._adaptive_weights(planes, post.reshape(3, 3, 2, 11, 11).transpose(1, 2), prior)
        self.assertEqual(weights.shape, (3, 3, 3, 1, 1))
        torch.testing.assert_close(weights[..., 0, 0], ref, atol=1e-6, rtol=1e-5)
        expected = pre + h.mix * (ref @ pre - mass * pre)
        torch.testing.assert_close(h(x), expected.reshape(3, 3, 2, 11, 11).transpose(1, 2).reshape_as(x),
                                   atol=1e-6, rtol=1e-5)

    def test_distant_context(self):
        x = torch.zeros(2, 6, 9, 9, device=DEVICE)
        tau = x.new_tensor([.005, .02, .08])
        x[:, :3, 1, 1] = x[:, :3, 5, 5] = torch.exp(-.01 / tau)
        x[1, :3, 8, 8] = 1.
        y = self.h(x)
        torch.testing.assert_close(y[:, :, 1, 1], y[:, :, 5, 5])
        self.assertGreater(abs((y[0, 0, 1, 1] - y[1, 0, 1, 1]).item()), 1e-5)
        torch.testing.assert_close(y[:1], self.h(x[:1]))
        local = layer("pixelwise").eval()
        local.load_state_dict(self.h.state_dict())
        z = local(x)
        torch.testing.assert_close(z[0, :, 1, 1], z[1, :, 1, 1])

    def test_matched_config(self):
        train, _ = build()
        key = "s9_evflownet-tsvm-hebb-global-adaptive_w1000_seed0"
        cfg = copy.deepcopy(train[key])
        cfg["model"]["hebbian"]["mode"] = "pixelwise"
        self.assertEqual(cfg, train[key.replace("global-adaptive", "pixelwise")])
