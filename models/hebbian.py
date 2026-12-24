"""Local Hebbian coupling for a polarity-split stack of reset time surfaces."""

import torch
import torch.nn.functional as F


class HebbianTS(torch.nn.Module):
    """Same-polarity connections within or across time scales and pixel locations.

    The two polarities share weights but never exchange activations. Read the
    previous weights, then update them from this training batch. No gradients
    or test-time updates to the filters. Adaptive mixing coefficients are
    recomputed for each window and never carried to the next one.
    """

    def __init__(self, scales, rate, mix, mode="spatiotemporal"):
        super().__init__()
        if scales < 2 or not 0 < rate <= 1 or not 0 < mix <= 1:
            raise ValueError("Need two or more scales and rate, mix in (0, 1]")
        self.fused = mode == "pixelwise-fused2"
        if self.fused and mix != 1.0:
            raise ValueError("A single output per polarity requires full fusion")
        self.pixelwise = mode in ("pixelwise", "pixelwise-spatiotemporal") or self.fused
        self.global_adaptive = mode == "global-adaptive"
        self.local_offsets = mode == "pixelwise-spatiotemporal"
        self.rate = rate
        self.mix = mix
        self.scales = scales
        self.outputs = 1 if self.fused else scales
        self.register_buffer("weight", torch.zeros(self.outputs, scales, 3, 3))
        same_tau = torch.eye(scales, dtype=torch.bool)[:, :, None, None]
        center = torch.zeros(3, 3, dtype=torch.bool)
        center[1, 1] = True
        if self.fused:
            # A single row pools all scales at this pixel, initially with equal prior.
            allowed = center.expand(1, scales, 3, 3).clone()
            self.weight[:, :, 1, 1].fill_(1.0 / scales)
        elif mode in ("temporal", "pixelwise", "global-adaptive"):
            allowed = ~same_tau & center
        elif mode == "spatial":
            allowed = same_tau & ~center
        elif mode == "spatiotemporal" or self.local_offsets:
            allowed = ~same_tau & ~center
        else:
            raise ValueError(f"Unknown HebbianTS mode: {mode}")
        self.register_buffer("allowed", allowed, persistent=False)

    def _adaptive_sources(self, planes):
        """Order the inputs exactly as the spatial kernel (scale, dy, dx)."""
        if not self.local_offsets:
            return planes, self.weight[:, :, 1, 1]
        b, pol, k, h, w = planes.shape
        patches = F.unfold(planes.reshape(b * pol, k, h, w), kernel_size=3, padding=1)
        return patches.reshape(b, pol, k * 9, h, w), self.weight.flatten(1)

    def _adaptive_weights(self, x, post, prior):
        """Effective [B, target, source, H, W] weights for one reset window.

        Use the shared filter output as a provisional postsynaptic response.
        Pool both polarities within a 3x3 patch or the full image of one sample.
        Global weights have singleton spatial dimensions for broadcasting.
        Only links allowed by the corresponding shared filter can contribute.
        """
        def pool_sum(z):
            z = z.sum(dim=1)  # polarities
            if self.global_adaptive:
                return z.sum(dim=(-2, -1), keepdim=True)
            pooled = F.avg_pool2d(z.flatten(1, -3), 3, stride=1, padding=1, divisor_override=1)
            return pooled.reshape_as(z)

        # x has one channel per source and post has one per output scale.
        cross = pool_sum(post.unsqueeze(3) * x.unsqueeze(2))
        pre_norm = pool_sum(x.square()).sqrt()
        post_norm = pool_sum(post.square()).sqrt()
        denom = post_norm.unsqueeze(2) * pre_norm.unsqueeze(1)
        similarity = (cross / denom.clamp_min(1e-8)).clamp_(0, 1)
        prior = prior[None, :, :, None, None]
        scores = prior * similarity
        total = scores.sum(dim=2, keepdim=True)
        # Keep the shared layer's warm-up and maximum mixing fraction.
        # If evidence is absent, fall back to the learned row.
        normalized = scores / total.clamp_min(1e-8)
        return torch.where(total > 1e-8, normalized * prior.sum(dim=2, keepdim=True), prior)

    @torch.no_grad()
    def forward(self, surface):
        # Channels are [pos(tau_1...tau_K), neg(tau_1...tau_K)].
        if surface.ndim != 4 or surface.shape[1] != 2 * self.scales:
            raise ValueError("Expected two polarity planes per time constant")
        x = surface.reshape(-1, self.scales, *surface.shape[-2:])
        neighbours = F.conv2d(x, self.weight, padding=1)
        # Each row has mass in [0, 1]. Keep the unused mass on the original input.
        mass = self.weight.sum((1, 2, 3))[None, :, None, None]
        y = neighbours if self.fused else x + self.mix * (neighbours - mass * x)
        if self.pixelwise or self.global_adaptive:
            planes = x.reshape(surface.size(0), 2, self.scales, *x.shape[-2:])
            sources, prior = self._adaptive_sources(planes)
            post = y.reshape(surface.size(0), 2, self.outputs, *x.shape[-2:])
            weights = self._adaptive_weights(sources, post, prior)
            local = (weights.unsqueeze(1) * sources.unsqueeze(2)).sum(dim=3)
            y = local.reshape_as(y) if self.fused else x + self.mix * (local.reshape_as(x) - mass * x)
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
        return y.reshape(surface.size(0), 2 * self.outputs, *surface.shape[-2:])
