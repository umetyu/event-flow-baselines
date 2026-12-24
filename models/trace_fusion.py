"""Two-channel reset time-surface fusion inspired by Miconi et al. (2018), Eqs. 1-2."""
import math

import torch
from torch import nn


class SaturationMeter(nn.Module):
    """Aggregate on-device, counting each nonzero pixel/polarity separately."""
    monitor=False
    totals=None

    @torch.no_grad()
    def measure(self,x,y):
        if not self.monitor:
            return
        active=x.amax(dim=2)>0
        values=y.detach().abs()
        stats=torch.stack([active.sum(),((values>=.95)&active).sum(),
                           ((values>=.99)&active).sum(),(~torch.isfinite(values)).sum()])
        if self.totals is None:
            self.totals=stats
        else:
            self.totals.add_(stats)

    def take_counts(self):
        r=self.totals
        self.totals=None
        return r.tolist() if r is not None else [0,0,0,0]


class SpatialFusion(SaturationMeter):
    """Parameter-free spatial Hebbian coactivation of different scales.

    3x3 convolution of eight neighbours at the other taus, same polarity.
    H_i is the sum of past pre/post products. A unit prior gives uniform
    initial weights. Only earlier snapshots affect the final readout.
    """
    def __init__(self,scales,steps,spatial_fixed):
        super().__init__()
        assert scales==3 and steps==4 and spatial_fixed
        kernel=(1-torch.eye(scales))[:,:,None,None].expand(-1,-1,3,3).clone()
        kernel[:,:,1,1]=0
        self.register_buffer("kernel",kernel/(8*(scales-1)))
        self.steps=steps

    def forward(self,surfaces):
        n,t,c,h,w=surfaces.shape
        assert (t,c)==(4,6)
        x=surfaces.reshape(n,4,2,3,h,w)
        past=x[:,:-1].reshape(-1,3,h,w)
        nearby=torch.nn.functional.conv2d(past,self.kernel,padding=1)
        trace=(past*nearby).reshape(n,3,2,3,h,w).sum(dim=1)
        weights=1+trace
        weights=weights/weights.sum(dim=2,keepdim=True)
        final=x[:,-1]
        y=torch.tanh((weights*final).sum(dim=2))
        self.measure(final,y)
        return y


class TraceFusion(SaturationMeter):
    """Shared parameters and a separate ephemeral trace per sample, polarity, tau and pixel."""

    # Each pair locates a source relative to the target in (row, column) order.
    offsets = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))

    def __init__(self, scales, plastic, steps=4, lagged_spatial=False):
        super().__init__()
        if scales != 3 or steps != 4:
            raise ValueError("Expected three taus and four cumulative snapshots")
        self.scales, self.steps = scales, steps
        self.w = nn.Parameter(torch.full((scales, 1, 1), 1.0 / scales))
        self.plastic = plastic
        self.lagged_spatial = lagged_spatial
        if lagged_spatial:
            if not plastic:
                raise ValueError("Delayed spatial traces require plasticity")
            # No fixed spatial convolution. Zero gain exactly matches the center-only model.
            self.spatial_alpha = nn.Parameter(torch.zeros(scales, len(self.offsets), 1, 1))
        if plastic:
            # Both initial predictions match. Alpha gets a gradient immediately,
            # eta gets a gradient once alpha has moved away from zero.
            self.alpha = nn.Parameter(torch.zeros_like(self.w))
            self.eta_logit = nn.Parameter(torch.tensor(math.log(0.2 / 0.8)))

    @classmethod
    def delayed_sources(cls, previous):
        """Eight zero-padded neighbours of the preceding cumulative snapshot."""
        height, width = previous.shape[-2:]
        padded = torch.nn.functional.pad(previous, (1, 1, 1, 1))
        return torch.stack([padded[..., 1+dy:1+dy+height, 1+dx:1+dx+width]
                            for dy, dx in cls.offsets], dim=3)

    def forward(self, surfaces):
        if surfaces.ndim != 5 or surfaces.shape[1:3] != (self.steps, 2 * self.scales):
            raise ValueError("Expected [batch, 4, 6, height, width]")
        frames = surfaces.unflatten(2, (2, self.scales)).unbind(1)
        if not self.plastic:
            # With alpha fixed to zero only the last snapshot affects the output.
            return torch.tanh((self.w * frames[-1]).sum(2))
        eta = self.eta_logit.sigmoid()
        trace = torch.zeros_like(frames[0])
        spatial = None  # reset for every window, including evaluation
        for i, x in enumerate(frames):
            drive = ((self.w + self.alpha * trace) * x).sum(2)
            if self.lagged_spatial and i > 0:
                previous = self.delayed_sources(frames[i-1])
                if spatial is not None:
                    drive = drive + (self.spatial_alpha * spatial * previous).sum((2, 3))
            y = torch.tanh(drive)
            if i + 1 < self.steps:
                trace = (1 - eta) * trace + eta * x * y.unsqueeze(2)
                if self.lagged_spatial and i > 0:
                    # Read before writing. A lagged pair first exists at snapshot 2.
                    pair = eta * previous * y[:, :, None, None]
                    spatial = pair if spatial is None else (1 - eta) * spatial + pair
        self.measure(x,y)
        return y
