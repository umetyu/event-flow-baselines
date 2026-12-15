"""Local Hebbian coupling for a polarity-split stack of reset time surfaces."""

import torch
import torch.nn.functional as F


class HebbianTS(torch.nn.Module):
    """Same-polarity connections within or across time scales and pixel locations.

    The two polarities share weights but never exchange activations. Read the
    previous weights, then update them from this training batch. No gradients
    or test-time adaptation. Only the learned filters persist across windows.
    """

    def __init__(self, scales, rate, mix, mode="spatiotemporal"):
        super().__init__()
        if scales < 2 or not 0 < rate <= 1 or not 0 < mix <= 1:
            raise ValueError("Need two or more scales and rate, mix in (0, 1]")
        self.rate = rate
        self.mix = mix
        self.scales = scales
        self.register_buffer("weight", torch.zeros(scales, scales, 3, 3))
        same_tau = torch.eye(scales, dtype=torch.bool)[:, :, None, None]
        center = torch.zeros(3, 3, dtype=torch.bool)
        center[1, 1] = True
        if mode == "temporal":
            allowed = ~same_tau & center
        elif mode == "spatial":
            allowed = same_tau & ~center
        elif mode == "spatiotemporal":
            allowed = ~same_tau & ~center
        else:
            raise ValueError(f"Unknown HebbianTS mode: {mode}")
        self.register_buffer("allowed", allowed, persistent=False)

    @torch.no_grad()
    def forward(self, surface):
        # Channels are [pos(tau_1...tau_K), neg(tau_1...tau_K)].
        if surface.ndim != 4 or surface.shape[1] != 2 * self.scales:
            raise ValueError("Expected two polarity planes per time constant")
        x = surface.reshape(-1, self.scales, *surface.shape[-2:])
        neighbours = F.conv2d(x, self.weight, padding=1)
        # Each row has mass in [0, 1]. Keep the unused mass on the original input.
        mass = self.weight.sum((1, 2, 3))[None, :, None, None]
        y = x + self.mix * (neighbours - mass * x)
        if self.training:
            # This primitive sums x_pre(p + offset) * y_post(p) over batch and
            # space without materializing patches. Normalize to mitigate the
            # larger magnitudes of long-tau channels, then compete per output.
            coactivity = torch.nn.grad.conv2d_weight(x, self.weight.shape, y, padding=1)
            pre = x.square().sum((0, 2, 3)).sqrt()
            post = y.square().sum((0, 2, 3)).sqrt()
            scale = (post[:, None] * pre[None, :]).clamp_min(1e-8)
            scores = (coactivity / scale[:, :, None, None]).clamp_min_(0)
            scores.masked_fill_(~self.allowed, 0)
            total = scores.sum((1, 2, 3), keepdim=True)
            target = torch.where(total > 0, scores / total.clamp_min(1e-8), self.weight)
            self.weight.lerp_(target, self.rate)
        return y.reshape_as(surface)
