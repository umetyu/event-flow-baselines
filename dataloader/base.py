from abc import abstractmethod

import numpy as np
import random
import torch

from .encodings import events_to_voxel, events_to_channels, events_to_image, get_hot_event_mask


class BaseDataLoader(torch.utils.data.Dataset):
    """
    Base class for dataloader.
    """

    def __init__(self, config, num_bins, round_encoding=False):
        self.config = config
        self.epoch = 0
        self.seq_num = 0
        self.samples = 0
        self.new_seq = False
        self.num_bins = num_bins
        self.round_encoding = round_encoding

        # batch-specific data augmentation mechanisms
        self.batch_augmentation = {}
        for mechanism in self.config["loader"]["augment"]:
            self.batch_augmentation[mechanism] = [False for i in range(self.config["loader"]["batch_size"])]

        for i, mechanism in enumerate(self.config["loader"]["augment"]):
            for batch in range(self.config["loader"]["batch_size"]):
                if np.random.random() < self.config["loader"]["augment_prob"][i]:
                    self.batch_augmentation[mechanism][batch] = True

        # time surfaces: per-pixel time and polarity of the most recent event (one entry per batch slot),
        # kept across the windows of a sequence (model.ts_memory, default) or rebuilt in every window.
        # model.ts_mode: "exp" (exp(-age / tau), one channel per tau), "rel" (tau = ts_taus x window length) or
        # "norm" (no decay: time of the last
        # event normalized to the window, [0, 1]; needs ts_memory false, no ts_taus)
        self.ts_taus = None
        self.ts_split = False
        self.ts_memory = True
        self.ts_mode = "exp"
        if self.config["model"].get("encoding", None) == "ts":
            self.ts_mode = self.config["model"].get("ts_mode", "exp")
            self.ts_memory = bool(self.config["model"].get("ts_memory", True))
            self.ts_split = bool(self.config["model"].get("ts_split_polarity", False))
            if self.ts_mode == "norm":
                if self.ts_memory:
                    raise ValueError("model.ts_mode norm (no decay) is defined within the window: set model.ts_memory false")
                self.ts_taus = np.asarray([np.inf])
            elif self.ts_mode in ("exp", "rel"):
                # rel: ts_taus are fractions of the window length (tau = r * (t_end - t_start)), so that the
                # decay has the same shape in windows of any length; defined within the window only
                if self.ts_mode == "rel" and self.ts_memory:
                    raise ValueError("model.ts_mode rel is defined within the window: set model.ts_memory false")
                self.ts_taus = np.asarray(self.config["model"]["ts_taus"], dtype=np.float64)
            else:
                raise ValueError("model.ts_mode must be exp, rel or norm")
            if len(self.ts_taus) * (2 if self.ts_split else 1) != num_bins:
                raise ValueError("model.num_bins must equal the number of model.ts_taus (x2 if ts_split_polarity)")
        self.ts_last = [None for i in range(self.config["loader"]["batch_size"])]
        self.ts_pol = [None for i in range(self.config["loader"]["batch_size"])]
        self.ts_tref = [None for i in range(self.config["loader"]["batch_size"])]

        # hot pixels
        if self.config["hot_filter"]["enabled"]:
            self.hot_idx = [0 for i in range(self.config["loader"]["batch_size"])]
            self.hot_events = [
                torch.zeros(self.config["loader"]["resolution"]) for i in range(self.config["loader"]["batch_size"])
            ]

    @abstractmethod
    def __getitem__(self, index):
        raise NotImplementedError

    @abstractmethod
    def get_events(self, history):
        raise NotImplementedError

    def reset_sequence(self, batch):
        """
        Reset sequence-specific variables.
        :param batch: batch index
        """

        self.seq_num += 1
        self.reset_ts(batch)
        if self.config["hot_filter"]["enabled"]:
            self.hot_idx[batch] = 0
            self.hot_events[batch] = torch.zeros(self.config["loader"]["resolution"])

        for i, mechanism in enumerate(self.config["loader"]["augment"]):
            if np.random.random() < self.config["loader"]["augment_prob"][i]:
                self.batch_augmentation[mechanism][batch] = True
            else:
                self.batch_augmentation[mechanism][batch] = False

    @staticmethod
    def event_formatting(xs, ys, ts, ps):
        """
        Reset sequence-specific variables.
        :param xs: [N] numpy array with event x location
        :param ys: [N] numpy array with event y location
        :param ts: [N] numpy array with event timestamp
        :param ps: [N] numpy array with event polarity ([-1, 1])
        :return xs: [N] tensor with event x location
        :return ys: [N] tensor with event y location
        :return ts: [N] tensor with normalized event timestamp
        :return ps: [N] tensor with event polarity ([-1, 1])
        """

        xs = torch.from_numpy(xs.astype(np.float32))
        ys = torch.from_numpy(ys.astype(np.float32))
        ts = torch.from_numpy(ts.astype(np.float32))
        ps = torch.from_numpy(ps.astype(np.float32)) * 2 - 1
        if ts.shape[0] > 0:
            ts = (ts - ts[0]) / (ts[-1] - ts[0])
        return xs, ys, ts, ps

    def augment_events(self, xs, ys, ps, batch):
        """
        Augment event sequence with horizontal, vertical, and polarity flips.
        :return xs: [N] tensor with event x location
        :return ys: [N] tensor with event y location
        :return ps: [N] tensor with event polarity ([-1, 1])
        :param batch: batch index
        :return xs: [N] tensor with augmented event x location
        :return ys: [N] tensor with augmented event y location
        :return ps: [N] tensor with augmented event polarity ([-1, 1])
        """

        for i, mechanism in enumerate(self.config["loader"]["augment"]):

            if mechanism == "Horizontal":
                if self.batch_augmentation["Horizontal"][batch]:
                    xs = self.config["loader"]["resolution"][1] - 1 - xs

            elif mechanism == "Vertical":
                if self.batch_augmentation["Vertical"][batch]:
                    ys = self.config["loader"]["resolution"][0] - 1 - ys

            elif mechanism == "Polarity":
                if self.batch_augmentation["Polarity"][batch]:
                    ps *= -1

        return xs, ys, ps

    def augment_frames(self, img, batch):
        """
        Augment APS frame with horizontal and vertical flips.
        :param img: [H x W] numpy array with APS intensity
        :param batch: batch index
        :return img: [H x W] augmented numpy array with APS intensity
        """
        if "Horizontal" in self.batch_augmentation:
            if self.batch_augmentation["Horizontal"][batch]:
                img = np.flip(img, 1)
        if "Vertical" in self.batch_augmentation:
            if self.batch_augmentation["Vertical"][batch]:
                img = np.flip(img, 0)
        return img

    def augment_flowmap(self, flowmap, batch):
        """
        Augment ground-truth optical flow map with horizontal and vertical flips.
        :param flowmap: [2 x H x W] numpy array with ground-truth (x, y) optical flow
        :param batch: batch index
        :return flowmap: [2 x H x W] augmented numpy array with ground-truth (x, y) optical flow
        """
        if "Horizontal" in self.batch_augmentation:
            if self.batch_augmentation["Horizontal"][batch]:
                flowmap = np.flip(flowmap, 2)
                flowmap[0, :, :] *= -1.0
        if "Vertical" in self.batch_augmentation:
            if self.batch_augmentation["Vertical"][batch]:
                flowmap = np.flip(flowmap, 1)
                flowmap[1, :, :] *= -1.0
        return flowmap

    def create_cnt_encoding(self, xs, ys, ps):
        """
        Creates a per-pixel and per-polarity event count and average timestamp representation.
        :param xs: [N] tensor with event x location
        :param ys: [N] tensor with event y location
        :param ps: [N] tensor with event polarity ([-1, 1])
        :return [2 x H x W] event representation
        """

        return events_to_channels(xs, ys, ps, sensor_size=self.config["loader"]["resolution"])

    def create_mask_encoding(self, xs, ys, ps):
        """
        Creates a per-pixel and per-polarity event count and average timestamp representation.
        :param xs: [N] tensor with event x location
        :param ys: [N] tensor with event y location
        :param ps: [N] tensor with event polarity ([-1, 1])
        :return [1 x H x W] event representation
        """

        event_mask = events_to_image(
            xs, ys, ps.abs(), sensor_size=self.config["loader"]["resolution"], accumulate=False
        )
        return event_mask.view((1, event_mask.shape[0], event_mask.shape[1]))

    def create_voxel_encoding(self, xs, ys, ts, ps):
        """
        Creates a spatiotemporal voxel grid tensor representation with a certain number of bins,
        as described in Section 3.1 of the paper 'Unsupervised Event-based Learning of Optical Flow,
        Depth, and Egomotion', Zhu et al., CVPR'19..
        Events are distributed to the spatiotemporal closest bins through bilinear interpolation.
        Positive events are added as +1, while negative as -1.
        :param xs: [N] tensor with event x location
        :param ys: [N] tensor with event y location
        :param ts: [N] tensor with normalized event timestamp
        :param ps: [N] tensor with event polarity ([-1, 1])
        :return [B x H x W] event representation
        """

        return events_to_voxel(
            xs,
            ys,
            ts,
            ps,
            self.num_bins,
            sensor_size=self.config["loader"]["resolution"],
            round_ts=self.round_encoding,
        )

    def reset_ts(self, batch):
        self.ts_last[batch] = None
        self.ts_pol[batch] = None
        self.ts_tref[batch] = None

    def create_ts_encoding(self, xs, ys, ts_raw, ps, batch):
        """
        Multi time-constant time surface ("last event only"). Every pixel keeps the time (and polarity)
        of its most recent event over all the windows of the current sequence (model.ts_memory false:
        of the current window only; model.ts_mode norm: no decay, see __init__); at the end of each
        window, t_end = time of the last event of the window, and for every time constant tau:
        - signed (default): one channel, p_last * exp(-(t_end - t_last) / tau), in [-1, 1]
        - model.ts_split_polarity: two channels, exp(-(t_end - t_last_pos) / tau) and the same for the
          last negative event, in [0, 1]; channel order [pos tau_1..tau_K, neg tau_1..tau_K]
        Pixels without events stay at 0.
        :param xs: [N] tensor with (augmented) event x location
        :param ys: [N] tensor with (augmented) event y location
        :param ts_raw: [N] numpy array with event timestamps in seconds (not normalized)
        :param ps: [N] tensor with (augmented) event polarity ([-1, 1])
        :param batch: batch slot, whose memory is updated
        :return [C x H x W] event representation, C = K or 2K
        """

        height, width = self.config["loader"]["resolution"]
        planes = 2 if self.ts_split else 1
        if not self.ts_memory:
            self.reset_ts(batch)  # only the events of this window
        if self.ts_last[batch] is None:
            self.ts_last[batch] = np.full((planes, height * width), -np.inf)
            self.ts_pol[batch] = np.zeros(height * width, dtype=np.float32)
            self.ts_tref[batch] = -np.inf

        num_events = xs.shape[0]
        if num_events > 0:
            idx = ys.numpy().astype(np.int64) * width + xs.numpy().astype(np.int64)
            pol = ps.numpy()
            if self.ts_split:
                for plane, mask in enumerate([pol > 0, pol <= 0]):
                    if mask.any():
                        sel = np.nonzero(mask)[0]
                        # index of the last event of every pixel: first occurrence in the reversed list
                        pixels, first_rev = np.unique(idx[sel][::-1], return_index=True)
                        self.ts_last[batch][plane, pixels] = ts_raw[sel[len(sel) - 1 - first_rev]]
            else:
                pixels, first_rev = np.unique(idx[::-1], return_index=True)
                last = num_events - 1 - first_rev
                self.ts_last[batch][0, pixels] = ts_raw[last]
                self.ts_pol[batch][pixels] = pol[last]
            self.ts_tref[batch] = ts_raw[-1]

        channels = len(self.ts_taus) * planes
        if not np.isfinite(self.ts_tref[batch]):
            return torch.zeros((channels, height, width))
        if self.ts_mode == "norm":
            # no decay: (t_last - t_start) / (t_end - t_start) of this window; pixels without events: 0
            t_start = ts_raw[0] if num_events > 0 else self.ts_tref[batch]
            span = self.ts_tref[batch] - t_start
            seen = np.isfinite(self.ts_last[batch])
            rel = np.zeros_like(self.ts_last[batch])
            rel[seen] = (self.ts_last[batch][seen] - t_start) / span if span > 0 else 1.0
            surface = rel[:, None, :]  # [planes, 1, H*W]
        else:
            age = self.ts_tref[batch] - self.ts_last[batch]  # [planes, H*W], inf for pixels without events
            taus = self.ts_taus
            if self.ts_mode == "rel":
                t_start = ts_raw[0] if num_events > 0 else self.ts_tref[batch]
                taus = taus * max(self.ts_tref[batch] - t_start, 1e-9)
            surface = np.exp(-age[:, None, :] / taus[None, :, None])  # [planes, K, H*W]
        if not self.ts_split:
            surface = surface * self.ts_pol[batch][None, None, :]
        return torch.from_numpy(surface.astype(np.float32).reshape(channels, height, width))

    @staticmethod
    def create_list_encoding(xs, ys, ts, ps):
        """
        Creates a four channel tensor with all the events in the input partition.
        :param xs: [N] tensor with event x location
        :param ys: [N] tensor with event y location
        :param ts: [N] tensor with normalized event timestamp
        :param ps: [N] tensor with event polarity ([-1, 1])
        :return [N x 4] event representation
        """

        return torch.stack([ts, ys, xs, ps])

    @staticmethod
    def create_polarity_mask(ps):
        """
        Creates a two channel tensor that acts as a mask for the input event list.
        :param ps: [N] tensor with event polarity ([-1, 1])
        :return [N x 2] event representation
        """

        event_list_pol_mask = torch.stack([ps, ps])
        event_list_pol_mask[0, :][event_list_pol_mask[0, :] < 0] = 0
        event_list_pol_mask[1, :][event_list_pol_mask[1, :] > 0] = 0
        event_list_pol_mask[1, :] *= -1
        return event_list_pol_mask

    def create_hot_mask(self, event_cnt, batch):
        """
        Creates a one channel tensor that can act as mask to remove pixel with high event rate.
        :param xs: [N] tensor with event x location
        :param ys: [N] tensor with event y location
        :param ps: [N] tensor with event polarity ([-1, 1])
        :return [H x W] binary mask
        """
        hot_update = torch.sum(event_cnt, dim=0)
        hot_update[hot_update > 0] = 1
        self.hot_events[batch] += hot_update
        self.hot_idx[batch] += 1
        event_rate = self.hot_events[batch] / self.hot_idx[batch]
        return get_hot_event_mask(
            event_rate,
            self.hot_idx[batch],
            max_px=self.config["hot_filter"]["max_px"],
            min_obvs=self.config["hot_filter"]["min_obvs"],
            max_rate=self.config["hot_filter"]["max_rate"],
        )

    def __len__(self):
        return 1000  # not used

    @staticmethod
    def custom_collate(batch):
        """
        Collects the different event representations and stores them together in a dictionary.
        """

        batch_dict = {}
        for key in batch[0].keys():
            batch_dict[key] = []
        for entry in batch:
            for key in entry.keys():
                batch_dict[key].append(entry[key])
        for key in batch_dict.keys():
            item = torch.stack(batch_dict[key])
            if len(item.shape) == 3:
                item = item.transpose(2, 1)
            batch_dict[key] = item
        return batch_dict

    def shuffle(self, flag=True):
        """
        Shuffles the training data.
        """

        if flag:
            random.shuffle(self.files)
