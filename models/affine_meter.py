"""Sample the last training window of each optimizer step, before clipping."""
import csv
import math
from pathlib import Path

import torch


class AffineMeter:
    def __init__(self):
        self.steps = 0

    @torch.no_grad()
    def observe(self, model):
        z = model.multires_unet.bottleneck.detach()
        fc = model.affine.fc
        pooled = model.affine.pool_features(z) if hasattr(model.affine, 'pool_features') else z.mean((2, 3))
        a = fc(pooled).tanh()
        spread = (a.amax(0) - a.amin(0)).amax()
        dead = (z.flatten(1).abs().amax(1) == 0).float().mean()
        stats = torch.stack((dead, (spread == 0).float(), spread, fc.weight.grad.norm(),
                             model.multires_unet.encoders[0].conv2d.weight.grad.norm()))
        if not self.steps:
            self.total = torch.zeros_like(stats)
        self.total.add_(stats)
        self.steps += 1
        return spread

    def flush(self, folder, name, epoch):
        if not self.steps:
            return
        values = (self.total / self.steps).tolist()
        if not all(math.isfinite(v) for v in values):
            raise FloatingPointError("Nonfinite affine diagnostics")
        print("AFFINE", name, epoch, self.steps, values, flush=True)
        if folder and name:
            path = Path(folder) / (name + ".affine.csv")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                if not stream.tell():
                    writer.writerow(["epoch", "steps", "zero_feature_fraction", "constant_batch_fraction",
                                     "mean_max_param_range", "mean_fc_grad_norm", "mean_encoder_grad_norm"])
                writer.writerow([epoch, self.steps, *values])
        self.steps = 0
