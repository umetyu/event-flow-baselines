"""Within-window lateral plasticity. No batch statistics or cross-window state."""
import torch
from torch.nn import functional as F

from .trace_fusion import SaturationMeter


class LateralPairs(SaturationMeter):
    """Pass through six accumulated TS channels and append three edges per polarity."""
    def __init__(self, taus, steps, lateral, *, eta=None, competition_beta=None, relative=False):
        super().__init__()
        expected = [0.25, 1., 4.] if relative else [0.005, 0.02, 0.08]
        if (relative or eta is not None or competition_beta is not None) and lateral != "conv_oja":
            raise ValueError("S26 options require conv_oja")
        if eta is not None and not 0 < eta <= 1:
            raise ValueError("Invalid Hebbian step size")
        if competition_beta is not None and not 0 < competition_beta <= 100:
            raise ValueError("Invalid competition strength")
        self.eta = eta
        self.competition_beta = competition_beta
        if list(taus) != expected or steps != 4:
            raise ValueError("Expected four snapshots of 5/20/80 ms TS")
        if lateral not in ("static", "pixel", "spatial", "oja", "lagpair", "pixel_oja", "diagonal", "conv_oja", "conv_pair"):
            raise ValueError("Unknown lateral rule")
        self.rule = lateral
        self.steps = steps
        if lateral in ("conv_oja", "conv_pair"):
            # One learnable 3x3 kernel per tau, shared across time and polarity.
            # Constant initialization preserves the RNG stream of S14 Oja.
            self.spatial_kernel = torch.nn.Parameter(torch.full((3, 1, 3, 3), 1 / 9))

    def conv_activation(self, a):
        flat = a.flatten(0, 2)
        y = F.conv2d(flat, self.spatial_kernel, padding=1, groups=3)
        # Match count_include_pad=False at initialization, including corners.
        support = F.avg_pool2d(flat.new_ones(1, 1, *a.shape[-2:]), 3, 1, 1)
        return (y / support).reshape_as(a)

    @staticmethod
    def products(a):
        x, y, z = a.unbind(-3)
        return torch.stack((x*y, x*z, y*z), dim=-3)

    def nonlinear(self, a):
        # Each output starts connected only to its own tau. All three posts
        # use the same pre-update matrix, separately at every pixel/polarity.
        w = torch.eye(3, device=a.device, dtype=a.dtype).view(1, 1, 3, 3, 1, 1)
        for pre in a.unbind(1):
            post = (w * pre.unsqueeze(2)).sum(3).tanh()
            if self.monitor:
                self.measure(pre.abs().unsqueeze(3), post)
            product = post.unsqueeze(3) * pre.unsqueeze(2)
            update = product / self.steps if self.eta is None else product * self.eta
            w = F.normalize(w + update, dim=3)
        return torch.stack([(w[:, :, i, j] + w[:, :, j, i])/2
                            for i, j in ((0, 1), (0, 2), (1, 2))], dim=2)

    def competition(self, maps):
        # Convert symmetric pairs to local participation per scale and polarity.
        # Centre with the strength-weighted mean of the same window, never a dataset statistic.
        a, b, c = maps.abs().unbind(2)
        scores = 0.5 * torch.stack((a+b, a+c, b+c), dim=2)
        mass = scores.sum(2, keepdim=True)
        local = scores / mass.clamp_min(1e-6)
        baseline = scores.sum((-2,-1), keepdim=True) / mass.sum((-2,-1), keepdim=True).clamp_min(1e-6)
        logits = torch.where(mass > 1e-6, local - baseline, 0.)
        return 3 * (self.competition_beta * logits).softmax(dim=2)

    def forward(self, stack):
        if self.rule in ("conv_oja", "conv_pair"):
            return self._encode(stack)
        with torch.no_grad():
            return self._encode(stack)

    def _encode(self, stack):
        if stack.ndim != 5 or stack.shape[1:3] != (self.steps, 6):
            raise ValueError("Expected N x 4 x 6 x H x W accumulated prefixes")
        n, _, _, h, w = stack.shape
        levels = stack.reshape(n, self.steps, 2, 3, h, w).log1p()
        if self.rule == "static":
            maps = self.products(levels[:, -1].tanh())
        else:
            # A tau can decay while another rises. Products of raw TS cannot
            # represent this counteractivation. The first prefix starts at zero.
            a = torch.diff(levels, dim=1, prepend=torch.zeros_like(levels[:, :1])).tanh()
            if self.rule == "conv_pair" and self.monitor:
                # S22 has only the input tanh. Count nonzero values before convolution.
                values = a.flatten(0, 1)
                self.measure(values.abs().unsqueeze(2), values)
            if self.rule in ("conv_oja", "conv_pair"):
                a = self.conv_activation(a)
            elif self.rule in ("spatial", "oja", "lagpair"):
                a = F.avg_pool2d(a.flatten(0, 2), 3, stride=1, padding=1,
                                 count_include_pad=False).reshape_as(a)
            if self.rule == "diagonal":
                # Matched control for Pixel. Keep only the diagonal of mean(a a^T).
                maps = a.square().mean(1)
            elif self.rule == "lagpair":
                # Shorter tau now, longer tau one prefix earlier. History is
                # empty at the first step. Keep S14's four-step denominator.
                short, mid, long = a.unbind(3)
                pairs = torch.stack((short[:, 1:]*mid[:, :-1],
                                     short[:, 1:]*long[:, :-1],
                                     mid[:, 1:]*long[:, :-1]), dim=3)
                maps = pairs.sum(1)/self.steps
            else:
                # S22 uses the same pair readout as S14 Spatial without a weight matrix.
                maps = self.nonlinear(a) if self.rule in ("oja", "pixel_oja", "conv_oja") else self.products(a).mean(1)
        ts = stack[:, -1]
        if self.competition_beta is not None:
            ts = ts * self.competition(maps).flatten(1, 2)
        return torch.cat((ts, maps.flatten(1, 2)), dim=1)
