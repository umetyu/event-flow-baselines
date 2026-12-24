"""Tests of reset, projection, local adaptation, checkpointing and model inputs."""
import copy
import os
from pathlib import Path
import unittest

import torch
import yaml

from experiments.matrix import build
from models.hebbian import HebbianTS
from models.model import EVFlowNet

MODES = ("pixelwise", "pixelwise-spatiotemporal", "pixelwise-fused2")
DEVICE = os.environ.get("PIXEL_TEST_DEVICE", "cpu")


def layer(mode):
    return HebbianTS(3, 0.01, 1. if mode == MODES[-1] else 0.25, mode).to(DEVICE)


def surface(batch, size):
    age = torch.rand(batch, 2, 1, size, size, device=DEVICE) * 0.05
    tau = age.new_tensor([0.005, 0.020, 0.080])[None, None, :, None, None]
    active = torch.rand_like(age) < 0.2
    return (active * torch.exp(-age/tau)).flatten(1, 2)


class TestPixelwise(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_reset_and_weights(self):
        for mode in (*MODES, "global-adaptive"):
            with self.subTest(mode=mode):
                h = layer(mode)
                x = surface(2, 17)
                y = h(x)
                self.assertEqual(y.shape[1], 2 if h.fused else 6)
                if not h.fused:
                    torch.testing.assert_close(x, y)
                self.assertFalse(h.weight[~h.allowed].any())
                self.assertTrue(h.weight[h.allowed].min() > 0)
                h.eval()
                saved = h.weight.clone()
                y = h(x)
                self.assertTrue(torch.isfinite(y).all())
                self.assertTrue((y >= -1e-6).all() and (y <= 1 + 1e-6).all())
                self.assertFalse(h(torch.zeros_like(x)).any())
                h(surface(3, 19))
                torch.testing.assert_close(h(x[:1]), y[:1], atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(h.weight, saved)
                new = layer(mode).eval()
                new.load_state_dict(h.state_dict(), strict=True)
                torch.testing.assert_close(new(x), y)
                x[:, 3:] = 0
                self.assertFalse(h(x)[:, h.outputs:].any())

    def test_spatial_offsets_and_temporal_centers(self):
        for mode, j in zip(MODES[:2], [1, 2]):
            h = layer(mode).eval()
            h.weight[0, 1, 1, j] = 1.
            x = torch.zeros(1, 6, 7, 7, device=DEVICE)
            x[0, 1, 3, 3] = 1.
            y = h(x)
            expected = torch.zeros_like(y[:, 0])
            expected[0, 3, 4-j] = .25
            torch.testing.assert_close(y[:, 0], expected)

    def test_ratio_changes_with_local_context(self):
        # Identical center inputs, different local coactivity.
        for mode in (MODES[0], MODES[2]):
            h = layer(mode).eval()
            if not h.fused:
                h.weight[0, 1:, 1, 1] = 0.5
            x = torch.zeros(1, 6, 9, 9, device=DEVICE)
            tau = x.new_tensor([.005, .02, .08])
            x[0, :3, 2, 2] = x[0, :3, 6, 6] = torch.exp(-.01 / tau)
            x[0, :3, 2, 3] = 1.
            y = h(x)
            self.assertGreater(abs((y[0, 0, 2, 2] - y[0, 0, 6, 6]).item()), 1e-5)
            if h.fused:
                self.assertTrue((y[:, 0] <= x[:, :3].amax(1) + 1e-6).all())
                self.assertTrue((y[:, 0] >= x[:, :3].amin(1) - 1e-6).all())

    def test_training_step(self):
        train, _ = build()
        for mode in (*MODES, "global-adaptive"):
            with self.subTest(mode=mode):
                name = f"s9_evflownet-tsvm-hebb-{mode}_w1000_seed0"
                cfg = train[name]
                path = Path(__file__).resolve().parents[1] / "configs" / "exp" / (name + ".yml")
                self.assertEqual(yaml.safe_load(path.read_text()), cfg)
                compare = copy.deepcopy(cfg)
                compare["model"].pop("hebbian")
                compare["experiment"] = "step6"
                self.assertEqual(compare, train["s6_evflownet-tsvm_w1000_seed0"])
                model = EVFlowNet(cfg["model"].copy()).to(DEVICE)
                channels = 2 if mode == MODES[-1] else 6
                self.assertEqual(model.multires_unet.num_bins, channels)
                self.assertEqual(model.num_bins, 6)
                batch, size = (8, 128) if DEVICE == "cuda" else (1, 32)
                x = surface(batch, size)
                cnt = x.new_zeros(batch, 2, size, size)
                optimizer = torch.optim.Adam(model.parameters(), lr=cfg["optimizer"]["lr"])
                model(x, cnt)
                flow = model(x, cnt)["flow"][-1]
                self.assertTrue(torch.isfinite(flow).all())
                flow.square().mean().backward()
                self.assertTrue(any(p.grad is not None for p in model.parameters()))
                optimizer.step()
                model.eval()
                with torch.no_grad():
                    val = surface(1, 256 if DEVICE == "cuda" else 48)
                    out = model(val, val[:, :2])["flow"][-1]
                    self.assertTrue(torch.isfinite(out).all())
                print(mode, "encoder channels", channels, "train/eval OK", flush=True)


if __name__ == "__main__":
    unittest.main()
