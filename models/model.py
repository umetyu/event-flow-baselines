"""
Adapted from UZH-RPG https://github.com/uzh-rpg/rpg_e2vid
"""

import torch

from .base import BaseModel
from .hebbian import HebbianTS
from .lateral import LateralPairs
from .trace_fusion import TraceFusion, SpatialFusion
from .model_util import copy_states, CropParameters
from .spiking_submodules import (
    ConvALIF,
    ConvALIFRecurrent,
    ConvLIF,
    ConvLIFRecurrent,
    ConvPLIF,
    ConvPLIFRecurrent,
    ConvXLIF,
    ConvXLIFRecurrent,
)
from .submodules import ConvGRU, ConvLayer, ConvLayer_, ConvLeaky, ConvLeakyRecurrent, ConvRecurrent
from .unet import (
    UNetRecurrent,
    MultiResUNet,
    MultiResUNetRecurrent,
    SpikingMultiResUNetRecurrent,
    LeakyMultiResUNetRecurrent,
)


class AffineFlowHead(torch.nn.Module):
    """
    Parametric flow in the spirit of EV-LayerSegNet (Farah et al., CVPRW 2025): K parametric motions per sample,
    predicted from the pooled bottleneck features, blended per pixel by K soft masks (softmax of the K
    channels the UNet predicts at every resolution). K = 1 is a single global motion (no mask).

        affine:     flow(x, y) = sum_k mask_k(x, y) * A_k [x, y, 1]^T                   (6 parameters per motion)
        quadratic:  flow(x, y) = sum_k mask_k(x, y) * A_k [x, y, 1, x^2, xy, y^2]^T     (12 parameters per motion)

    with x, y in [-1, 1] over the (padded) input. Quadratic motions cover a plane seen under a small camera motion
    and camera rotation exactly; affine motions only approximate them. Like the dense head, the output is in the
    network's normalized flow units (the loss scales it).
    """

    def __init__(self, in_channels, num_motions, quadratic=False):
        super().__init__()
        self.num_motions = num_motions
        self.num_basis = 6 if quadratic else 3
        self.fc = torch.nn.Linear(in_channels, 2 * self.num_basis * num_motions)
        torch.nn.init.zeros_(self.fc.weight)  # starts at zero flow, like a tanh head near 0
        torch.nn.init.zeros_(self.fc.bias)

    def forward(self, bottleneck, mask_logits):
        """
        :param bottleneck: N x C x h x w features after the residual blocks
        :param mask_logits: list of N x K x H_s x W_s mask logits, one per resolution
        :return: list of N x 2 x H_s x W_s flows, list of N x K x H_s x W_s masks, N x K x 2 x B parameters
        """

        params = torch.tanh(self.fc(bottleneck.mean(dim=(2, 3)))).view(-1, self.num_motions, 2, self.num_basis)
        flows, masks = [], []
        for logits in mask_logits:
            n, _, h, w = logits.shape
            ys = torch.linspace(-1, 1, h, device=logits.device, dtype=logits.dtype).view(1, 1, 1, h, 1)
            xs = torch.linspace(-1, 1, w, device=logits.device, dtype=logits.dtype).view(1, 1, 1, 1, w)
            basis = [xs, ys, torch.ones_like(xs)]
            if self.num_basis == 6:
                basis += [xs * xs, xs * ys, ys * ys]
            # N x K x 2 x H x W
            motion = sum(params[..., b, None, None] * basis[b] for b in range(self.num_basis))
            mask = torch.softmax(logits, dim=1) if self.num_motions > 1 else torch.ones_like(logits)
            flows.append((mask.unsqueeze(2) * motion).sum(dim=1))
            masks.append(mask)
        return flows, masks, params


def relative_depth_flow(params, logits, translation=None, *, centered=False, angular=False):
    """K=1 affine plus learned relative inverse depth, not a metric pose estimate.

    S10/S11 tie parallax to the affine offset and trace. S12 predicts an
    independent 3-vector for the first-order translational motion field.
    Its image-plane coefficients absorb focal length and unknown scale.
    For constant depth both formulations yield an affine field.
    """
    n,_,h,w=logits.shape
    rho=torch.nn.functional.softplus(logits)+1e-4
    rho=rho/rho.mean(dim=(2,3),keepdim=True)
    x=torch.linspace(-1,1,w,device=logits.device,dtype=logits.dtype).view(1,1,1,w)
    y=torch.linspace(-1,1,h,device=logits.device,dtype=logits.dtype).view(1,1,h,1)
    if angular:
        # S18: first-order spatial approximation near the image centre.
        # Normalized image-motion coefficients, not a calibrated camera pose.
        if centered or translation is not None:
            raise ValueError("Angular motion uses only the six global coefficients")
        wx, wy, wz, tx, ty, tz = params.reshape(n, 6, 1, 1).split(1, dim=1)
        u = -wy + y * wz + rho * (x * tz - tx)
        v =  wx - x * wz + rho * (y * tz - ty)
        return torch.cat((u, v), 1), rho
    a,b,c,d,e,f=params.reshape(n,6,1,1).split(1,dim=1)
    if centered:
        # An independent zero-initialized translation times (rho-1) would
        # starve BOTH heads of gradients. Seed it with affine motion.
        if translation is None:
            raise ValueError("Centered parallax requires translation corrections")
        dx, dy, dz = translation.reshape(n, 3, 1, 1).split(1, dim=1)
        radial = (a + e)/2 + dz
        u = a*x + b*y + c + (rho-1)*(c - dx + radial*x)
        v = d*x + e*y + f + (rho-1)*(f - dy + radial*y)
        return torch.cat((u, v), 1), rho
    if translation is not None:
        # Image x right, y down. Positive tz expands the field outwards.
        # The base affine remains independent of the inverse-depth map.
        tx, ty, tz = translation.reshape(n, 3, 1, 1).split(1, dim=1)
        u = a*x + b*y + c + rho*(x*tz - tx)
        v = d*x + e*y + f + rho*(y*tz - ty)
        return torch.cat((u, v), 1), rho

    radial=(a+e)*0.5
    u=a*x+b*y+c+(rho-1)*(c+radial*x)
    v=d*x+e*y+f+(rho-1)*(f+radial*y)
    return torch.cat((u,v),1),rho


def smooth_logits(z, factor):
    """Limit spatial detail before positive inverse-depth normalization."""
    small = torch.nn.functional.avg_pool2d(z, factor, ceil_mode=True)
    return torch.nn.functional.interpolate(small, size=z.shape[-2:], mode="bilinear",
                                           align_corners=False)


class DepthAffineHead(AffineFlowHead):
    def __init__(self, in_channels, num_motions, quadratic=False, *, separate_translation=False, centered=False, angular=False, grid=1):
        if num_motions != 1 or quadratic:
            raise ValueError("Depth head requires a single affine motion")
        if grid not in (1, 2, 4) or (grid != 1 and (separate_translation or centered or angular)):
            raise ValueError("A spatial grid requires tied affine + depth")
        super().__init__(in_channels * grid * grid, num_motions)
        self.grid = grid
        if angular and (separate_translation or centered):
            raise ValueError("Angular motion has no extra translation head")
        self.angular = angular
        self.centered = centered
        self.translation = None
        if separate_translation:
            # Match S11's zero-flow start without changing subsequent RNG draws.
            with torch.random.fork_rng(devices=[]):
                self.translation = torch.nn.Linear(in_channels, 3)
            torch.nn.init.zeros_(self.translation.weight)
            torch.nn.init.zeros_(self.translation.bias)

    def pool_features(self, z):
        if self.grid == 1:
            return z.mean((2, 3))
        return torch.nn.functional.adaptive_avg_pool2d(z, (self.grid, self.grid)).flatten(1)

    def forward(self, bottleneck, logits):
        pooled = self.pool_features(bottleneck)
        params = self.fc(pooled).tanh().view(-1, 1, 2, 3)
        translation = None if self.translation is None else self.translation(pooled).tanh()
        fields = [relative_depth_flow(params, z, translation, centered=self.centered, angular=self.angular) for z in logits]
        return [p[0] for p in fields], [p[1] for p in fields], params


def pop_flow_head(unet_kwargs, net_kwargs):
    """Reads flow_head ("dense", "affine" or "quadratic") and affine_k (number of motions K); for the parametric
    heads the UNet predicts K mask logits."""

    head = unet_kwargs.pop("flow_head", "dense") or "dense"
    num_motions = int(unet_kwargs.pop("affine_k", 1) or 1)
    if head == "affine_depth" and num_motions != 1:
        raise ValueError("Depth head requires one global affine")
    if head not in ("dense", "affine", "quadratic", "affine_depth"):
        raise ValueError("flow_head must be dense, affine or quadratic, got " + str(head))
    if head != "dense":
        net_kwargs["num_output_channels"] = num_motions
        net_kwargs["final_activation"] = None
    return head, num_motions


class E2VID(BaseModel):
    """
    E2VID architecture (adapted for optical flow estimation), as described in the paper "High Speed and High
    Dynamic Range Video with an Event Camera", Rebecq et al., TPAMI 2021.
    """

    def __init__(self, unet_kwargs):
        super().__init__()

        norm = None
        use_upsample_conv = True
        if "norm" in unet_kwargs.keys():
            norm = unet_kwargs["norm"]
        if "use_upsample_conv" in unet_kwargs.keys():
            use_upsample_conv = unet_kwargs["use_upsample_conv"]

        E2VID_kwargs = {
            "base_num_channels": unet_kwargs["base_num_channels"],
            "num_encoders": 3,
            "num_residual_blocks": 2,
            "num_output_channels": 2,
            "skip_type": "sum",
            "norm": norm,
            "use_upsample_conv": use_upsample_conv,
            "kernel_size": unet_kwargs["kernel_size"],
            "channel_multiplier": 2,
            "recurrent_block_type": "convlstm",
            "final_activation": "tanh",
        }

        self.crop = None
        self.mask = unet_kwargs["mask_output"]
        self.norm_input = False if "norm_input" not in unet_kwargs.keys() else unet_kwargs["norm_input"]
        self.encoding = unet_kwargs["encoding"]
        self.num_bins = unet_kwargs["num_bins"]
        self.num_encoders = E2VID_kwargs["num_encoders"]

        unet_kwargs.update(E2VID_kwargs)
        unet_kwargs.pop("name", None)
        unet_kwargs.pop("encoding", None)
        unet_kwargs.pop("round_encoding", None)
        unet_kwargs.pop("ts_taus", None)
        unet_kwargs.pop("ts_split_polarity", None)
        unet_kwargs.pop("ts_mode", None)
        unet_kwargs.pop("ts_memory", None)
        unet_kwargs.pop("flow_dt_ref", None)
        unet_kwargs.pop("norm_input", None)
        unet_kwargs.pop("mask_output", None)
        unet_kwargs.pop("spiking_neuron", None)

        self.unetrecurrent = UNetRecurrent(unet_kwargs)

    @property
    def states(self):
        return copy_states(self.unetrecurrent.states)

    @states.setter
    def states(self, states):
        self.unetrecurrent.states = states

    def detach_states(self):
        detached_states = []
        for state in self.unetrecurrent.states:
            if type(state) is tuple:
                tmp = []
                for hidden in state:
                    tmp.append(hidden.detach())
                detached_states.append(tuple(tmp))
            else:
                detached_states.append(state.detach())
        self.unetrecurrent.states = detached_states

    def reset_states(self):
        self.unetrecurrent.states = [None] * self.unetrecurrent.num_states

    def init_cropping(self, width, height, safety_margin=0):
        self.crop = CropParameters(width, height, self.num_encoders, safety_margin)

    def forward(self, event_voxel, event_cnt, log=False):
        """
        :param event_voxel: N x num_bins x H x W
        :param event_cnt: N x 4 x H x W per-polarity event cnt and average timestamp
        :param log: log activity
        :return: output dict with list of [N x 2 X H X W] (x, y) displacement within event_tensor.
        """

        # input encoding
        if self.encoding in ("voxel", "ts"):  # ts: time surface, see dataloader/base.py
            x = event_voxel
        elif self.encoding == "cnt" and self.num_bins == 2:
            x = event_cnt
        else:
            print("Model error: Incorrect input encoding.")
            raise AttributeError

        # normalize input
        if self.norm_input:
            mean, stddev = (
                x[x != 0].mean(),
                x[x != 0].std(),
            )
            x[x != 0] = (x[x != 0] - mean) / stddev

        # pad input
        if self.crop is not None:
            x = self.crop.pad(x)

        # forward pass
        flow = self.unetrecurrent.forward(x)

        # log activity
        if log:
            raise NotImplementedError("Activity logging not implemented")
        else:
            activity = None

        # crop output
        if self.crop is not None:
            flow = flow[:, :, self.crop.iy0 : self.crop.iy1, self.crop.ix0 : self.crop.ix1]
            flow = flow.contiguous()

        return {"flow": [flow], "activity": activity}


class FireNet(BaseModel):
    """
    FireNet architecture (adapted for optical flow estimation), as described in the paper "Fast Image
    Reconstruction with an Event Camera", Scheerlinck et al., WACV 2020.
    """

    head_neuron = ConvLayer_
    ff_neuron = ConvLayer_
    rec_neuron = ConvGRU
    residual = False
    num_recurrent_units = 7
    kwargs = [{}] * num_recurrent_units
    w_scale_pred = None

    def __init__(self, unet_kwargs):
        super().__init__()
        self.num_bins = unet_kwargs["num_bins"]
        base_num_channels = unet_kwargs["base_num_channels"]
        kernel_size = unet_kwargs["kernel_size"]
        self.encoding = unet_kwargs["encoding"]
        self.norm_input = False if "norm_input" not in unet_kwargs.keys() else unet_kwargs["norm_input"]
        self.mask = unet_kwargs["mask_output"]
        ff_act, rec_act = unet_kwargs["activations"]
        if type(unet_kwargs["spiking_neuron"]) is dict:
            for kwargs in self.kwargs:
                kwargs.update(unet_kwargs["spiking_neuron"])

        self.head = self.head_neuron(self.num_bins, base_num_channels, kernel_size, activation=ff_act, **self.kwargs[0])

        self.G1 = self.rec_neuron(
            base_num_channels, base_num_channels, kernel_size, activation=rec_act, **self.kwargs[1]
        )
        self.R1a = self.ff_neuron(
            base_num_channels, base_num_channels, kernel_size, activation=ff_act, **self.kwargs[2]
        )
        self.R1b = self.ff_neuron(
            base_num_channels, base_num_channels, kernel_size, activation=ff_act, **self.kwargs[3]
        )

        self.G2 = self.rec_neuron(
            base_num_channels, base_num_channels, kernel_size, activation=rec_act, **self.kwargs[4]
        )
        self.R2a = self.ff_neuron(
            base_num_channels, base_num_channels, kernel_size, activation=ff_act, **self.kwargs[5]
        )
        self.R2b = self.ff_neuron(
            base_num_channels, base_num_channels, kernel_size, activation=ff_act, **self.kwargs[6]
        )

        self.pred = ConvLayer(
            base_num_channels, out_channels=2, kernel_size=1, activation="tanh", w_scale=self.w_scale_pred
        )

        self.reset_states()

    @property
    def states(self):
        return copy_states(self._states)

    @states.setter
    def states(self, states):
        self._states = states

    def detach_states(self):
        detached_states = []
        for state in self.states:
            if type(state) is tuple:
                tmp = []
                for hidden in state:
                    tmp.append(hidden.detach())
                detached_states.append(tuple(tmp))
            else:
                detached_states.append(state.detach())
        self.states = detached_states

    def reset_states(self):
        self._states = [None] * self.num_recurrent_units

    def init_cropping(self, width, height):
        pass

    def forward(self, event_voxel, event_cnt, log=False):
        """
        :param event_voxel: N x num_bins x H x W
        :param event_cnt: N x 4 x H x W per-polarity event cnt and average timestamp
        :param log: log activity
        :return: output dict with list of [N x 2 X H X W] (x, y) displacement within event_tensor.
        """

        # input encoding
        if self.encoding in ("voxel", "ts"):  # ts: time surface, see dataloader/base.py
            x = event_voxel
        elif self.encoding == "cnt" and self.num_bins == 2:
            x = event_cnt
        else:
            print("Model error: Incorrect input encoding.")
            raise AttributeError

        # normalize input
        if self.norm_input:
            mean, stddev = (
                x[x != 0].mean(),
                x[x != 0].std(),
            )
            x[x != 0] = (x[x != 0] - mean) / stddev

        # forward pass
        x1, self._states[0] = self.head(x, self._states[0])

        x2, self._states[1] = self.G1(x1, self._states[1])
        x3, self._states[2] = self.R1a(x2, self._states[2])
        x4, self._states[3] = self.R1b(x3, self._states[3], residual=x2 if self.residual else 0)

        x5, self._states[4] = self.G2(x4, self._states[4])
        x6, self._states[5] = self.R2a(x5, self._states[5])
        x7, self._states[6] = self.R2b(x6, self._states[6], residual=x5 if self.residual else 0)

        flow = self.pred(x7)

        # log activity
        if log:
            activity = {}
            name = [
                "0:input",
                "1:head",
                "2:G1",
                "3:R1a",
                "4:R1b",
                "5:G2",
                "6:R2a",
                "7:R2b",
                "8:pred",
            ]
            for n, l in zip(name, [x, x1, x2, x3, x4, x5, x6, x7, flow]):
                activity[n] = l.detach().ne(0).float().mean().item()
        else:
            activity = None

        return {"flow": [flow], "activity": activity}


class EVFlowNet(BaseModel):
    """
    EV-FlowNet architecture, as described in the paper "EV-FlowNet: Self-Supervised Optical
    Flow for Event-based Cameras", Zhu et al., RSS 2018.
    """

    def __init__(self, unet_kwargs):
        super().__init__()

        EVFlowNet_kwargs = {
            "base_num_channels": unet_kwargs["base_num_channels"],
            "num_encoders": 4,
            "num_residual_blocks": 2,
            "num_output_channels": 2,
            "skip_type": "concat",
            "norm": None,
            "use_upsample_conv": True,
            "kernel_size": unet_kwargs["kernel_size"],
            "channel_multiplier": 2,
            "final_activation": "tanh",
        }

        self.crop = None
        self.mask = unet_kwargs["mask_output"]
        self.norm_input = False if "norm_input" not in unet_kwargs.keys() else unet_kwargs["norm_input"]
        self.encoding = unet_kwargs["encoding"]
        self.num_bins = unet_kwargs["num_bins"]
        self.num_encoders = EVFlowNet_kwargs["num_encoders"]
        self.flow_head, num_motions = pop_flow_head(unet_kwargs, EVFlowNet_kwargs)

        hebbian = unet_kwargs.pop("hebbian", None)
        self.hebbian = None
        trace = unet_kwargs.pop("trace_fusion", None)
        if hebbian is not None and trace is not None:
            raise ValueError("Choose only one time-surface frontend")
        if hebbian is not None or trace is not None:
            taus = unet_kwargs.get("ts_taus", [])
            relative = (unet_kwargs.get("ts_mode") == "rel" and trace is not None
                        and trace.get("lateral") == "conv_oja")
            if (self.encoding != "ts" or not unet_kwargs.get("ts_split_polarity")
                    or unet_kwargs.get("ts_memory", True) or (not relative and unet_kwargs.get("ts_mode") != "exp")
                    or self.num_bins != 2 * len(taus) or self.norm_input or "input_dt_ref" in unet_kwargs):
                raise ValueError("HebbianTS requires unnormalized, polarity-split reset exponential TS")
            if trace is not None and "lateral" in trace:
                if not unet_kwargs.get("ts_accumulate"):
                    raise ValueError("Lateral updates require summed time surfaces")
                self.hebbian = LateralPairs(taus, relative=relative, **trace)
                unet_kwargs["num_bins"] = 12
            elif trace is not None:
                fusion = SpatialFusion if trace.get("spatial_fixed",False) else TraceFusion
                self.hebbian = fusion(len(taus), **trace)
                unet_kwargs["num_bins"] = 2
            else:
                self.hebbian = HebbianTS(len(taus), **hebbian)
                unet_kwargs["num_bins"] = 2 * self.hebbian.outputs

        self.affine_grid = unet_kwargs.pop("affine_grid", 1)
        if self.affine_grid != 1 and self.flow_head != "affine_depth":
            raise ValueError("Only affine_depth supports a spatial readout")
        composition = unet_kwargs.pop("depth_composition", "legacy")
        if composition not in ("legacy", "separate_translation", "centered", "angular"):
            raise ValueError(f"Unknown depth_composition: {composition}")
        if composition != "legacy" and self.flow_head != "affine_depth":
            raise ValueError("Translation requires affine_depth")
        self.depth_pool = unet_kwargs.pop("depth_pool", 1)
        if self.depth_pool != 1 and (self.depth_pool != 4 or self.flow_head != "affine_depth"):
            raise ValueError("Depth smoothing requires affine_depth with factor 4")
        self.depth_gn_zero = unet_kwargs.pop("depth_gn_zero", False)
        if self.depth_gn_zero and self.flow_head != "affine_depth":
            raise ValueError("depth_gn_zero requires affine_depth")
        unet_kwargs.update(EVFlowNet_kwargs)
        unet_kwargs.pop("name", None)
        unet_kwargs.pop("eval", None)
        unet_kwargs.pop("encoding", None)
        unet_kwargs.pop("round_encoding", None)
        for key in ("ts_taus","ts_split_polarity","ts_mode","ts_memory","flow_dt_ref",
                    "mask_output","norm_input","spiking_neuron","ts_accumulate"):
            unet_kwargs.pop(key,None)

        # Only the first convolution gets an extra channel. Keep the voxel/TS bin count unchanged.
        if unet_kwargs.pop("input_dt_ref", None) is not None:
            if self.encoding not in ("voxel", "ts") or self.norm_input:
                raise ValueError("Duration input requires voxel or TS with norm_input=False")
            unet_kwargs["num_bins"] += 1
        self.leaky_affine_output = unet_kwargs.pop("leaky_affine_output", False)
        self.multires_unet = MultiResUNet(unet_kwargs)
        if self.leaky_affine_output:
            if self.flow_head != "affine" or num_motions != 1:
                raise ValueError("Leaky residual outputs require a single affine motion")
            blocks = self.multires_unet.resblocks
            if self.leaky_affine_output == "all":
                for block in blocks:
                    block.leaky_output = True
            elif self.leaky_affine_output is True:
                blocks[-1].leaky_output = True  # S24
            else:
                raise ValueError("Expected false, true (last block), or 'all'")
        if self.depth_gn_zero:
            # Reuse the existing 1x1 convolutions so random initialization
            # of the other layers and the optimizer parameter order stay fixed.
            heads = self.multires_unet.preds
            for index, pred in enumerate(heads):
                conv = pred.conv2d
                torch.nn.init.zeros_(conv.weight)
                torch.nn.init.zeros_(conv.bias)
                heads[index] = torch.nn.Sequential(
                    torch.nn.GroupNorm(1, conv.in_channels, affine=False), pred
                )
        channels = self.multires_unet.max_num_channels
        if self.flow_head == "affine_depth":
            self.affine = DepthAffineHead(
                channels, num_motions, separate_translation=composition in ("separate_translation", "centered"),
                centered=composition == "centered", angular=composition == "angular", grid=self.affine_grid
            )
        elif self.flow_head == "dense":
            self.affine = None
        else:
            self.affine = AffineFlowHead(channels, num_motions, self.flow_head == "quadratic")

    def detach_states(self):
        pass

    def reset_states(self):
        pass

    def init_cropping(self, width, height, safety_margin=0):
        self.crop = CropParameters(width, height, self.num_encoders, safety_margin)

    def forward(self, event_voxel, event_cnt, log=False):
        """
        :param event_voxel: N x num_bins x H x W
        :param event_cnt: N x 4 x H x W per-polarity event cnt and average timestamp
        :param log: log activity
        :return: output dict with list of [N x 2 X H X W] (x, y) displacement within event_tensor.
        """

        # input encoding
        if self.encoding in ("voxel", "ts"):  # ts: time surface, see dataloader/base.py
            x = event_voxel
        elif self.encoding == "cnt" and self.num_bins == 2:
            x = event_cnt
        else:
            print("Model error: Incorrect input encoding.")
            raise AttributeError

        if self.hebbian is not None:
            x = self.hebbian(x)

        # normalize input
        if self.norm_input:
            mean, stddev = (
                x[x != 0].mean(),
                x[x != 0].std(),
            )
            x[x != 0] = (x[x != 0] - mean) / stddev

        # pad input
        if self.crop is not None:
            x = self.crop.pad(x)

        # forward pass
        multires_flow = self.multires_unet.forward(x)
        if self.depth_pool > 1:
            multires_flow = [smooth_logits(z, self.depth_pool) for z in multires_flow]
        if self.depth_gn_zero and self.training:
            self.depth_logits = [v.detach() for v in multires_flow]
        masks = None
        if self.affine is not None:
            multires_flow, masks, _ = self.affine(self.multires_unet.bottleneck, multires_flow)
            if self.depth_gn_zero and self.training:
                self.depth_maps = [v.detach() for v in masks]

        # log activity
        if log:
            raise NotImplementedError("Activity logging not implemented")
        else:
            activity = None

        # upsample flow estimates to the original input resolution
        flow_list = []
        for flow in multires_flow:
            flow_list.append(
                torch.nn.functional.interpolate(
                    flow,
                    scale_factor=(
                        multires_flow[-1].shape[2] / flow.shape[2],
                        multires_flow[-1].shape[3] / flow.shape[3],
                    ),
                )
            )

        # crop output
        if self.crop is not None:
            for i, flow in enumerate(flow_list):
                flow_list[i] = flow[:, :, self.crop.iy0 : self.crop.iy1, self.crop.ix0 : self.crop.ix1]
                flow_list[i] = flow_list[i].contiguous()

        out = {"flow": flow_list, "activity": activity}
        if masks is not None:
            mask = masks[-1]
            if self.crop is not None:
                mask = mask[:, :, self.crop.iy0 : self.crop.iy1, self.crop.ix0 : self.crop.ix1].contiguous()
            out["relative_inverse_depth" if self.flow_head=="affine_depth" else "masks"] = mask
        return out


class FireFlowNet(FireNet):
    """
    EV-FireFlowNet architecture, as described in the paper "Back to Event Basics: Self
    Supervised Learning of Image Reconstruction from Event Data via Photometric Constancy",
    Paredes-Valles et al., CVPR 2021.
    """

    head_neuron = ConvLayer_
    ff_neuron = ConvLayer_
    rec_neuron = ConvLayer_
    residual = False
    w_scale_pred = 0.01


class RecEVFlowNet(BaseModel):
    """
    Recurrent version of the EV-FlowNet architecture from the paper "EV-FlowNet: Self-Supervised Optical
    Flow for Event-based Cameras", Zhu et al., RSS 2018.
    """

    unet_type = MultiResUNetRecurrent
    recurrent_block_type = "convgru"
    spiking_feedforward_block_type = None

    def __init__(self, unet_kwargs):
        super().__init__()

        norm = None
        use_upsample_conv = True
        if "norm" in unet_kwargs.keys():
            norm = unet_kwargs["norm"]
        if "use_upsample_conv" in unet_kwargs.keys():
            use_upsample_conv = unet_kwargs["use_upsample_conv"]

        RecEVFlowNet_kwargs = {
            "base_num_channels": unet_kwargs["base_num_channels"],
            "num_encoders": 4,
            "num_residual_blocks": 2,
            "num_output_channels": 2,
            "skip_type": "concat",
            "norm": norm,
            "use_upsample_conv": use_upsample_conv,
            "kernel_size": unet_kwargs["kernel_size"],
            "channel_multiplier": 2,
            "recurrent_block_type": self.recurrent_block_type,
            "final_activation": "tanh",
            "spiking_feedforward_block_type": self.spiking_feedforward_block_type,
            "spiking_neuron": unet_kwargs["spiking_neuron"],
        }

        self.crop = None
        self.mask = unet_kwargs["mask_output"]
        self.norm_input = False if "norm_input" not in unet_kwargs.keys() else unet_kwargs["norm_input"]
        self.encoding = unet_kwargs["encoding"]
        self.num_bins = unet_kwargs["num_bins"]
        self.num_encoders = RecEVFlowNet_kwargs["num_encoders"]
        self.flow_head, num_motions = pop_flow_head(unet_kwargs, RecEVFlowNet_kwargs)

        unet_kwargs.update(RecEVFlowNet_kwargs)
        unet_kwargs.pop("name", None)
        unet_kwargs.pop("encoding", None)
        unet_kwargs.pop("round_encoding", None)
        unet_kwargs.pop("ts_taus", None)
        unet_kwargs.pop("ts_split_polarity", None)
        unet_kwargs.pop("ts_mode", None)
        unet_kwargs.pop("ts_memory", None)
        unet_kwargs.pop("flow_dt_ref", None)
        unet_kwargs.pop("norm_input", None)
        unet_kwargs.pop("mask_output", None)

        self.multires_unetrec = self.unet_type(unet_kwargs)
        self.affine = (
            AffineFlowHead(self.multires_unetrec.max_num_channels, num_motions, self.flow_head == "quadratic")
            if self.flow_head != "dense"
            else None
        )

    @property
    def states(self):
        return copy_states(self.multires_unetrec.states)

    @states.setter
    def states(self, states):
        self.multires_unetrec.states = states

    def detach_states(self):
        detached_states = []
        for state in self.multires_unetrec.states:
            if type(state) is tuple:
                tmp = []
                for hidden in state:
                    tmp.append(hidden.detach())
                detached_states.append(tuple(tmp))
            else:
                detached_states.append(state.detach())
        self.multires_unetrec.states = detached_states

    def reset_states(self):
        self.multires_unetrec.states = [None] * self.multires_unetrec.num_states

    def init_cropping(self, width, height, safety_margin=0):
        self.crop = CropParameters(width, height, self.num_encoders, safety_margin)

    def forward(self, event_voxel, event_cnt, log=False):
        """
        :param event_voxel: N x num_bins x H x W
        :param event_cnt: N x 4 x H x W per-polarity event cnt and average timestamp
        :param log: log activity
        :return: output dict with list of [N x 2 X H X W] (x, y) displacement within event_tensor.
        """

        # input encoding
        if self.encoding in ("voxel", "ts"):  # ts: time surface, see dataloader/base.py
            x = event_voxel
        elif self.encoding == "cnt" and self.num_bins == 2:
            x = event_cnt
        else:
            print("Model error: Incorrect input encoding.")
            raise AttributeError

        # normalize input
        if self.norm_input:
            mean, stddev = (
                x[x != 0].mean(),
                x[x != 0].std(),
            )
            x[x != 0] = (x[x != 0] - mean) / stddev

        # pad input
        if self.crop is not None:
            x = self.crop.pad(x)

        # forward pass
        multires_flow = self.multires_unetrec.forward(x)
        masks = None
        if self.affine is not None:
            multires_flow, masks, _ = self.affine(self.multires_unetrec.bottleneck, multires_flow)

        # log activity
        if log:
            raise NotImplementedError("Activity logging not implemented")
        else:
            activity = None

        # upsample flow estimates to the original input resolution
        flow_list = []
        for flow in multires_flow:
            flow_list.append(
                torch.nn.functional.interpolate(
                    flow,
                    scale_factor=(
                        multires_flow[-1].shape[2] / flow.shape[2],
                        multires_flow[-1].shape[3] / flow.shape[3],
                    ),
                )
            )

        # crop output
        if self.crop is not None:
            for i, flow in enumerate(flow_list):
                flow_list[i] = flow[:, :, self.crop.iy0 : self.crop.iy1, self.crop.ix0 : self.crop.ix1]
                flow_list[i] = flow_list[i].contiguous()

        out = {"flow": flow_list, "activity": activity}
        if masks is not None:
            mask = masks[-1]
            if self.crop is not None:
                mask = mask[:, :, self.crop.iy0 : self.crop.iy1, self.crop.ix0 : self.crop.ix1].contiguous()
            out["masks"] = mask
        return out


class SpikingRecEVFlowNet(RecEVFlowNet):
    """
    Spiking recurrent version of the EV-FlowNet architecture from the paper "EV-FlowNet: Self-Supervised Optical
    Flow for Event-based Cameras", Zhu et al., RSS 2018.
    """

    unet_type = SpikingMultiResUNetRecurrent
    recurrent_block_type = "lif"
    spiking_feedforward_block_type = "lif"


class PLIFRecEVFlowNet(RecEVFlowNet):
    """
    Spiking recurrent version of the EV-FlowNet architecture from the paper "EV-FlowNet: Self-Supervised Optical
    Flow for Event-based Cameras", Zhu et al., RSS 2018.
    """

    unet_type = SpikingMultiResUNetRecurrent
    recurrent_block_type = "plif"
    spiking_feedforward_block_type = "plif"


class ALIFRecEVFlowNet(RecEVFlowNet):
    """
    Spiking recurrent version of the EV-FlowNet architecture from the paper "EV-FlowNet: Self-Supervised Optical
    Flow for Event-based Cameras", Zhu et al., RSS 2018.
    """

    unet_type = SpikingMultiResUNetRecurrent
    recurrent_block_type = "alif"
    spiking_feedforward_block_type = "alif"


class XLIFRecEVFlowNet(RecEVFlowNet):
    """
    Spiking recurrent version of the EV-FlowNet architecture from the paper "EV-FlowNet: Self-Supervised Optical
    Flow for Event-based Cameras", Zhu et al., RSS 2018.
    """

    unet_type = SpikingMultiResUNetRecurrent
    recurrent_block_type = "xlif"
    spiking_feedforward_block_type = "xlif"


class RNNRecEVFlowNet(RecEVFlowNet):
    """
    Recurrent version of the EV-FlowNet architecture from the paper "EV-FlowNet: Self-Supervised Optical
    Flow for Event-based Cameras", Zhu et al., RSS 2018.
    """

    unet_type = MultiResUNetRecurrent
    recurrent_block_type = "convrnn"


class LeakyRecEVFlowNet(RecEVFlowNet):
    """
    Leaky recurrent version of the EV-FlowNet architecture from the paper "EV-FlowNet: Self-Supervised Optical
    Flow for Event-based Cameras", Zhu et al., RSS 2018.
    """

    unet_type = LeakyMultiResUNetRecurrent
    recurrent_block_type = "convleaky"


class RNNFireNet(FireNet):
    """
    Recurrent FireNet architecture of convolutional neurons for dense optical flow estimation from events.
    """

    head_neuron = ConvLayer_
    ff_neuron = ConvLayer_
    rec_neuron = ConvRecurrent
    residual = False


class LeakyFireNet(FireNet):
    """
    Recurrent FireNet architecture of leaky/stateful convolutional neurons for dense optical flow estimation from events.
    """

    head_neuron = ConvLeaky
    ff_neuron = ConvLeaky
    rec_neuron = ConvLeakyRecurrent
    residual = False


class LIFFireNet(FireNet):
    """
    Spiking FireNet architecture of LIF neurons for dense optical flow estimation from events.
    """

    head_neuron = ConvLIF
    ff_neuron = ConvLIF
    rec_neuron = ConvLIFRecurrent
    residual = False
    w_scale_pred = 0.01


class PLIFFireNet(FireNet):
    """
    Spiking FireNet architecture of PLIF neurons for dense optical flow estimation from events.
    """

    head_neuron = ConvPLIF
    ff_neuron = ConvPLIF
    rec_neuron = ConvPLIFRecurrent
    residual = False
    w_scale_pred = 0.01


class ALIFFireNet(FireNet):
    """
    Spiking FireNet architecture of ALIF neurons for dense optical flow estimation from events.
    """

    head_neuron = ConvALIF
    ff_neuron = ConvALIF
    rec_neuron = ConvALIFRecurrent
    residual = False
    w_scale_pred = 0.01


class XLIFFireNet(FireNet):
    """
    Spiking FireNet architecture of XLIF neurons for dense optical flow estimation from events.
    """

    head_neuron = ConvXLIF
    ff_neuron = ConvXLIF
    rec_neuron = ConvXLIFRecurrent
    residual = False
    w_scale_pred = 0.01


class LIFFireFlowNet(FireNet):
    """
    Spiking FireFlowNet architecture to investigate the power of implicit recurrency in SNNs.
    """

    head_neuron = ConvLIF
    ff_neuron = ConvLIF
    rec_neuron = ConvLIF
    residual = False
    w_scale_pred = 0.01


class LeakyFireFlowNet(FireNet):
    """
    FireFlowNet architecture with leaky internal state.
    """

    head_neuron = ConvLeaky
    ff_neuron = ConvLeaky
    rec_neuron = ConvLeaky
    residual = False
