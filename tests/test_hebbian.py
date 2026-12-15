"""Run with python -m unittest tests.test_hebbian."""

import unittest

import torch

from experiments.matrix import build
from models.hebbian import HebbianTS
from models.model import EVFlowNet


class TestHebbianTS(unittest.TestCase):
    def test_causality_neighbours_and_polarity(self):
        layer = HebbianTS(3, rate=1., mix=0.25)
        x = torch.zeros(1, 6, 5, 5)
        x[0, 0, 2, 2] = x[0, 1, 2, 3] = 1
        torch.testing.assert_close(layer(x), x)
        expected = torch.zeros_like(layer.weight)
        expected[0, 1, 1, 2] = expected[1, 0, 1, 0] = 1
        torch.testing.assert_close(layer.weight, expected)
        layer(torch.zeros_like(x))
        torch.testing.assert_close(layer.weight, expected)
        layer.eval()
        probe = torch.zeros_like(x)
        probe[0, 4, 2, 3] = 1
        y = layer(probe)
        self.assertEqual(y[0, 3, 2, 2].item(), 0.25)
        self.assertEqual(y[:, :3].count_nonzero().item(), 0)
        torch.testing.assert_close(layer.weight, expected)

    def test_connection_modes(self):
        train, _ = build()
        original = train["s9_evflownet-tsvm-hebb_w1000_seed0"]
        for mode, count, channel, col in (("temporal", 2, 1, 2), ("spatial", 8, 0, 3),
                                          ("spatiotemporal", 16, 1, 3)):
            with self.subTest(mode=mode):
                if mode != "spatiotemporal":
                    variant = train[f"s9_evflownet-tsvm-hebb-{mode}_w1000_seed0"]
                    self.assertEqual(variant["model"]["hebbian"].pop("mode"), mode)
                    self.assertEqual(variant, original)
                layer = HebbianTS(3, rate=1., mix=0.25, mode=mode)
                self.assertEqual(layer.allowed.sum((1, 2, 3)).tolist(), [count] * 3)
                x = torch.ones(1, 6, 5, 5)
                torch.testing.assert_close(layer(x), x)
                for i, j, row, column in layer.weight.nonzero().tolist():
                    self.assertEqual(i == j, mode == "spatial")
                    self.assertEqual((row, column) == (1, 1), mode == "temporal")
                self.assertEqual(layer.weight.count_nonzero().item(), 3 * count)
                probe = torch.zeros_like(x)
                probe[0, channel, 2, col] = 1
                output = layer.eval()(probe)
                self.assertGreater(output[0, 0, 2, 2].item(), 0)
                self.assertEqual(output[:, 3:].count_nonzero().item(), 0)
        with self.assertRaises(ValueError):
            HebbianTS(3, rate=0.01, mix=0.25, mode="unknown")

    def test_normalized_update_and_reload(self):
        layer = HebbianTS(3, rate=0.01, mix=0.25)
        self.assertFalse(list(layer.parameters()))
        for _ in range(50):
            y = layer(torch.rand(2, 6, 12, 12))
            self.assertTrue(((y >= 0) & (y <= 1)).all())
        self.assertTrue((layer.weight.sum((1, 2, 3)) <= 1.00001).all())
        self.assertFalse(layer.weight[~layer.allowed].any())
        self.assertTrue(layer.weight[layer.allowed].min() > 0)
        other = HebbianTS(3, rate=0.01, mix=0.25)
        other.load_state_dict(layer.state_dict(), strict=True)
        torch.testing.assert_close(other.eval()(y), layer.eval()(y))

    def test_matched_baseline(self):
        train, _ = build()
        base = train["s6_evflownet-tsvm_w1000_seed0"]
        trial = train["s9_evflownet-tsvm-hebb_w1000_seed0"]
        torch.manual_seed(0)
        control = EVFlowNet(base["model"].copy())
        torch.manual_seed(0)
        model = EVFlowNet(trial["model"].copy())
        self.assertEqual(trial["model"].pop("hebbian"), {"rate": 0.01, "mix": 0.25})
        trial["experiment"] = base["experiment"]
        self.assertEqual(trial, base)
        torch.testing.assert_close(dict(model.named_parameters()), dict(control.named_parameters()))
        x = torch.rand(1, 6, 32, 32)
        cnt = torch.zeros(1, 2, 32, 32)
        output = model(x, cnt)["flow"][-1]
        torch.testing.assert_close(output, control(x, cnt)["flow"][-1])
        output.mean().backward()
        self.assertTrue(any(p.grad is not None for p in model.parameters()))
        saved = model.hebbian.weight.clone()
        model.eval()
        model.reset_states()
        model(x, cnt)
        torch.testing.assert_close(model.hebbian.weight, saved)


if __name__ == "__main__":
    unittest.main()
