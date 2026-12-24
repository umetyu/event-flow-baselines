"""Training only. Sample the final event window of each optimizer update."""
import csv
import math
from pathlib import Path

import torch


class DepthMeter:
    def __init__(self):
        self.steps = 0

    @torch.no_grad()
    def observe(self, model):
        values = []
        self.sizes = []
        for z, rho, head in zip(model.depth_logits, model.depth_maps, model.multires_unet.preds):
            grad = head[1].conv2d.weight.grad
            sd = rho.flatten(1).std(dim=1, unbiased=False)
            values.append(torch.stack([z.mean(), sd.mean(), (sd < 1e-6).float().mean(),
                                       grad.norm(), z.amin(), rho.amin(), z.amax(), rho.amax()]))
            self.sizes.append(z.shape[-1])
        batch = torch.stack(values)
        if not self.steps:
            self.total = torch.zeros_like(batch[:, :4])
            self.low = batch[:, 4:6].clone()
            self.high = batch[:, 6:8].clone()
        self.total.add_(batch[:, :4])
        self.low = torch.minimum(self.low, batch[:, 4:6])
        self.high = torch.maximum(self.high, batch[:, 6:8])
        self.steps += 1

    def flush(self, folder, name, epoch):
        if not self.steps:
            return
        stats = torch.cat([self.total / self.steps, self.low, self.high], 1).tolist()
        if not all(math.isfinite(v) for row in stats for v in row):
            raise FloatingPointError("non-finite depth diagnostics")
        print("DEPTH", epoch, "steps", self.steps, "finest", stats[-1], flush=True)
        if folder and name:
            path = Path(folder) / (name + ".depth.csv")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", newline="") as stream:
                writer = csv.writer(stream)
                if stream.tell() == 0:
                    writer.writerow(["epoch","size","steps","logit_mean","rho_spatial_std",
                                     "fraction_sd_lt_1e-6","head_grad_l2_preclip","logit_min",
                                     "rho_min","logit_max","rho_max"])
                for size, row in zip(self.sizes, stats):
                    writer.writerow([epoch, size, self.steps] + row)
        self.steps = 0
