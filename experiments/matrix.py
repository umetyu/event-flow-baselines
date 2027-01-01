"""
Generates the training/evaluation configs of the baseline study into configs/exp/.

    python experiments/matrix.py            # (re)generate all configs
    python experiments/matrix.py --list     # only print the experiment table

The generated files are committed so that every run can be traced back to a file in the repository.
Edit this script (not the generated files) to change the study.

Naming: <step>_<model>-<input>_w<events per forward pass>_seed<seed>.yml

Step 2 (input representation x memory), training setup identical to Hagenaars et al. 2021:
    leaky / RNN / GRU, count input  -> past kept in the network state. These six are models of the
                                       paper (Table 1); its spiking variants are not retrained here.
    no memory, count input          -> NOT in the paper: lower bound, no motion information in the input
    no memory, voxel input          -> past encoded in the input by hand. evflownet-voxel9 is the
                                       counterpart of the literature row "EV-FlowNet [56]" of Table 1;
                                       evflownet-voxel5 / fireflownet-voxel5 are NOT in the paper
The paper reports one result per model and no seeds; the three seeds are an addition.
Step 3 (how much past in the input): the same networks with longer input windows. NOT in the paper.
Step 4 (AffineObjects): initial configs on the simulated dataset of EV-LayerSegNet. NOT yet run.
Step 5 (time surfaces): non-recurrent EV-FlowNet with a signed multi time-constant time surface as
    input ("last event only", see dataloader/base.py), tau = 2/8/32/128/512 ms (ts5) and 5/20/80 ms (ts3),
    either one signed channel per tau or one channel per tau and polarity (suffix "pol"),
    plus the count and voxel5 baselines again. Same training as step 2, and in addition a validation
    loss on MVSEC chunks after every epoch (experiments/make_val_chunks.py). The validation loss is
    only monitored; the saved weights are still those of the lowest training loss.
Step 5b (overfitting check): ts5pol, count and voxel5 again with intermediate checkpoints (every epoch
    for the first 10 epochs, then every 10th) and the weights of the lowest validation loss, so that the
    MVSEC AEE can be measured per epoch (experiments/plot_ckpt_aee.py). Second validation set: MVSEC
    outdoor_day2 (val_loss_od2); its lowest-loss weights (val_od2_best) are evaluated on MVSEC dt=1/dt=4.
    (experiments/posthoc_val.py computes a validation loss of stored checkpoints after training.)
"""

import argparse
import copy
import os

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "configs", "exp")

# Training setup of the paper (configs/train_ANN.yml): 1k events per forward pass, loss every 10k
# events (10 forward passes per backward pass), 128x128 crops, batch 8, 100 epochs, Adam 2e-4.
BASE = {
    "experiment": "Default",
    "data": {"path": "${EVFLOW_DATA}/training/", "mode": "events", "window": 1000, "window_loss": 10000},
    "model": {
        "name": "FireNet",
        "encoding": "cnt",
        "round_encoding": False,
        "norm_input": False,
        "num_bins": 2,
        "base_num_channels": 32,
        "kernel_size": 3,
        "activations": ["relu", None],
        "mask_output": True,
    },
    "spiking_neuron": None,
    "loss": {"flow_regul_weight": 0.001, "clip_grad": 100.0, "overwrite_intermediate": False},
    "optimizer": {"name": "Adam", "lr": 0.0002},
    "loader": {
        "n_epochs": 100,
        "batch_size": 8,
        "resolution": [128, 128],
        "augment": ["Horizontal", "Vertical", "Polarity"],
        "augment_prob": [0.5, 0.5, 0.5],
        "gpu": 0,
        "seed": 0,
    },
    "vis": {"verbose": False, "enabled": False, "px": 400, "store_grads": False},
    "hot_filter": {"enabled": False, "max_px": 100, "min_obvs": 5, "max_rate": 0.8},
}

# tag: (class in models/model.py, input encoding, input channels, learning rate, memory)
MODELS = {
    # EV-FlowNet family (encoder-decoder)
    "evflownet-cnt": ("EVFlowNet", "cnt", 2, 2e-4, "none"),
    "evflownet-voxel5": ("EVFlowNet", "voxel", 5, 2e-4, "none"),
    "evflownet-voxel9": ("EVFlowNet", "voxel", 9, 2e-4, "none"),  # input of Zhu et al. 2019, see ZHU2019
    "leaky-evflownet-cnt": ("LeakyRecEVFlowNet", "cnt", 2, 2e-4, "leaky"),
    "rnn-evflownet-cnt": ("RNNRecEVFlowNet", "cnt", 2, 5e-5, "rnn"),  # lr from the upstream config comment
    "gru-evflownet-cnt": ("RecEVFlowNet", "cnt", 2, 2e-4, "gru"),
    # FireNet family (lightweight, full resolution)
    "fireflownet-cnt": ("FireFlowNet", "cnt", 2, 2e-4, "none"),
    "fireflownet-voxel5": ("FireFlowNet", "voxel", 5, 2e-4, "none"),
    "leaky-firenet-cnt": ("LeakyFireNet", "cnt", 2, 2e-4, "leaky"),
    "rnn-firenet-cnt": ("RNNFireNet", "cnt", 2, 2e-4, "rnn"),
    "gru-firenet-cnt": ("FireNet", "cnt", 2, 2e-4, "gru"),
}

STEP2_SEEDS = [0, 1, 2]

# Counterpart of the literature row "EV-FlowNet [56]" (Zhu et al., CVPR 2019): non-recurrent network,
# voxel grid with B=9 bins, one forward pass per loss. Zhu et al. use N=30000 events on 256x256; the
# same number of events per pixel on the 128x128 training crops is 7500. Everything else (training
# data, loss, optimizer) is the pipeline of this repository, NOT the one of Zhu et al.
ZHU2019 = ("evflownet-voxel9", 7500)
STEP3_MODELS = ["evflownet-cnt", "evflownet-voxel5", "gru-evflownet-cnt"]
STEP3_WINDOWS = [2500, 5000, 10000]  # divisors of the 10k-event loss window; 1000 is covered by step 2

# AffineObjects is 640x480, i.e. ~19x more pixels than the 128x128 crops above. The windows are
# scaled accordingly, and the loss window equals the 200k events used to train EV-LayerSegNet.
STEP4_MODELS = {
    "evflownet-voxel5": (200000, 200000, 8),  # events per pass, events per loss, batch size
    "gru-evflownet-cnt": (20000, 200000, 2),
    "gru-firenet-cnt": (20000, 200000, 2),
}


# Step 5: time constants in seconds; the validation data are MVSEC chunks at full resolution.
STEP5_TS = {
    "evflownet-ts5": [0.002, 0.008, 0.032, 0.128, 0.512],
    "evflownet-ts3": [0.005, 0.02, 0.08],
}
STEP5_BASELINES = ["evflownet-cnt", "evflownet-voxel5"]
VALIDATION = {"enabled": True, "path": "${EVFLOW_DATA}/validation_mvsec/", "resolution": [256, 256], "batch_size": 8}
# Step 5b: second validation set, MVSEC outdoor_day2 (the MVSEC training sequence, not used for testing),
# made with tools/convert_mvsec_raw.py + experiments/make_val_chunks.py --chunks 8
VALIDATION_OD2 = {"enabled": True, "path": "${EVFLOW_DATA}/validation_od2/", "resolution": [256, 256], "batch_size": 8}
# Step 5b: intermediate checkpoints after epochs 0..dense-1 and every `every` epochs (and the last one)
CHECKPOINTS = {"dense": 10, "every": 10}


# Step 6: the 3 x 3 table of the meeting of 2026-11-27. Networks: EV-FlowNet (no memory) and the ConvGRU
# EV-FlowNet of Hagenaars et al. (C-Max row). Inputs: voxel (5 bins), event count image, time surface.
# Time surfaces, one per polarity (2 channels):
#   "tsn"    no decay: time of the last event in the window, normalized to the window ([0, 1]), as the
#            timestamp channels of Zhu et al. 2018; built from the window only
#   "tsw<ms>" exp(-(t_end - t_last) / tau) with one tau, kept across the windows of a sequence
#            (classic time surface, HOTS); tau in ms
# Same training as step 5b; validation on outdoor_day2 only (val_loss_od2, val_od2_best): the MVSEC chunks
# come from the test sequences and choosing weights with them did not help (2026-12-02). Intermediate
# checkpoints and the full state for cluster/submit_extend.sh. Already covered: EV-FlowNet voxel5 / cnt (s5b), ConvGRU cnt (authors' weights).
STEP6_NETS = {"evflownet": "evflownet-cnt", "gru-evflownet": "gru-evflownet-cnt"}
STEP6_TAUS_MS = [5, 20, 80]
STEP6_FLOW_DT_REF = 0.01437  # mean input window on UZH-FPV (1000 events), seconds
# ConvGRU with the learning rate of 2e-4 collapsed in 5 of 8 runs within 5 epochs (voxel / time surface inputs);
# the ConvGRU row is trained again with 5e-5 (learning rate of the recurrent networks in configs/train_ANN.yml)
STEP6_GRU_LRS = [5e-5]
STEP6_LOW_PRIORITY = ["s6_gru-evflownet-cnt_w1000_seed0"]  # ConvGRU count, trained here instead of the authors' weights
# fewer stored weights than step 5b (home quota): epochs 0-4, 9, 19, 49 and every 50th (99, 149, 199)
STEP7_AFFINE_K = [1, 2, 4]  # number of affine motions (K = 1: one global affine flow, no mask)
STEP6_CHECKPOINTS = {"epochs": [0, 1, 2, 3, 4, 9, 19, 49], "every": 50}
# stop a run whose loss stays above 1.5 x its best for 2 epochs (collapsed CMax training)
STEP6_COLLAPSE = {"factor": 1.5, "epochs": 2}


def monitor_aee(config):
    """Record current weights, independent of best-loss checkpoint selection."""
    config["epoch_aee"] = {
        "aee_od2_dt1": "configs/exp/eval_od2_dt1.yml",
        "aee_mvsec_dt1": "configs/exp/eval_mvsec_dt1.yml",
    }
    config["epoch_aee_steps"] = {"aee_mvsec_dt1": STEP6_CHECKPOINTS["epochs"] + [99, 149, 199]}


def step6_input(config, kind):
    model = config["model"]
    if kind == "voxel5":
        model.update(encoding="voxel", num_bins=5)
    elif kind == "cnt":
        model.update(encoding="cnt", num_bins=2)
    elif kind == "tsn":
        model.update(encoding="ts", num_bins=2, ts_mode="norm", ts_memory=False, ts_split_polarity=True)
    elif kind.startswith("tsv"):  # one tau in ms, within the window (no carry-over)
        tau = float(kind[3:]) / 1000.0
        model.update(encoding="ts", num_bins=2, ts_mode="exp", ts_memory=False, ts_split_polarity=True, ts_taus=[tau])
    elif kind.startswith("tsr"):  # tau = r x window length, within the window ("tsr1.4" -> r = 1.4)
        model.update(encoding="ts", num_bins=2, ts_mode="rel", ts_memory=False, ts_split_polarity=True,
                     ts_taus=[float(kind[3:])])
    elif kind == "tsm":  # three taus at once (5, 20, 80 ms), kept across windows: 2 polarities x 3 = 6 channels
        model.update(encoding="ts", num_bins=2 * len(STEP6_TAUS_MS), ts_mode="exp", ts_memory=True,
                     ts_split_polarity=True, ts_taus=[t / 1000.0 for t in STEP6_TAUS_MS])
    elif kind.startswith("tsw"):
        tau = float(kind[3:]) / 1000.0
        model.update(encoding="ts", num_bins=2, ts_mode="exp", ts_memory=True, ts_split_polarity=True, ts_taus=[tau])
    else:
        raise ValueError(kind)


def train_config(tag, window, seed, experiment):
    name, encoding, num_bins, lr, _ = MODELS[tag]
    config = copy.deepcopy(BASE)
    config["experiment"] = experiment
    config["data"]["window"] = window
    config["model"]["name"] = name
    config["model"]["encoding"] = encoding
    config["model"]["num_bins"] = num_bins
    config["optimizer"]["lr"] = lr
    config["loader"]["seed"] = seed
    return config


def eval_config(path, mode, window, window_eval, metrics, resolution, flow_scaling):
    return {
        "data": {"path": path, "mode": mode, "window": window, "window_eval": window_eval},
        "model": {"mask_output": True},
        "metrics": {"name": metrics, "flow_scaling": flow_scaling},
        "loader": {"batch_size": 1, "resolution": resolution, "augment": [], "gpu": 0},
        "vis": {"enabled": False, "px": 400, "bars": False, "activity": False, "store": False},
        "hot_filter": {"enabled": True, "max_px": 100, "min_obvs": 5, "max_rate": 0.8},
    }


def build():
    train, evals = {}, {}

    for tag in MODELS:
        if tag == ZHU2019[0]:
            continue
        for seed in STEP2_SEEDS:
            train["s2_{}_w1000_seed{}".format(tag, seed)] = train_config(tag, 1000, seed, "step2")

    tag, window = ZHU2019
    config = train_config(tag, window, 0, "step2")
    config["data"]["window_loss"] = window
    train["s2_{}_w{}_seed0".format(tag, window)] = config

    for tag in STEP3_MODELS:
        for window in STEP3_WINDOWS:
            train["s3_{}_w{}_seed0".format(tag, window)] = train_config(tag, window, 0, "step3")

    for tag, (window, window_loss, batch_size) in STEP4_MODELS.items():
        config = train_config(tag, window, 0, "step4")
        config["data"]["path"] = "${AFFINE_DATA}/train/h5/"
        config["data"]["window_loss"] = window_loss
        config["loader"]["resolution"] = [480, 640]
        config["loader"]["batch_size"] = batch_size
        train["s4_affine_{}_w{}_seed0".format(tag, window)] = config

    for tag, taus in STEP5_TS.items():
        for split in [False, True]:
            config = train_config("evflownet-cnt", 1000, 0, "step5")
            config["model"]["encoding"] = "ts"
            config["model"]["num_bins"] = len(taus) * (2 if split else 1)
            config["model"]["ts_taus"] = taus
            config["model"]["ts_split_polarity"] = split
            config["validation"] = copy.deepcopy(VALIDATION)
            train["s5_{}{}_w1000_seed0".format(tag, "pol" if split else "")] = config
    for tag in STEP5_BASELINES:
        config = train_config(tag, 1000, 0, "step5")
        config["validation"] = copy.deepcopy(VALIDATION)
        train["s5_{}_w1000_seed0".format(tag)] = config
    for name in ["s5_evflownet-ts5pol_w1000_seed0", "s5_evflownet-cnt_w1000_seed0", "s5_evflownet-voxel5_w1000_seed0"]:
        config = copy.deepcopy(train[name])
        config["experiment"] = "step5b"
        config["checkpoints"] = copy.deepcopy(CHECKPOINTS)
        config["validation_extra"] = {"od2": copy.deepcopy(VALIDATION_OD2)}
        train[name.replace("s5_", "s5b_", 1)] = config

    for net, base_tag in STEP6_NETS.items():
        kinds = ["tsn"] + ["tsw{}".format(t) for t in STEP6_TAUS_MS]
        if net == "gru-evflownet":
            kinds = ["voxel5", "cnt"] + kinds
        for kind in kinds:
            config = train_config(base_tag, 1000, 0, "step6")
            step6_input(config, kind)
            config["validation_extra"] = {"od2": copy.deepcopy(VALIDATION_OD2)}
            config["checkpoints"] = copy.deepcopy(STEP6_CHECKPOINTS)
            config["collapse"] = copy.deepcopy(STEP6_COLLAPSE)
            train["s6_{}-{}_w1000_seed0".format(net, kind)] = config
            if net == "gru-evflownet":
                for lr in STEP6_GRU_LRS:
                    config_lr = copy.deepcopy(config)
                    config_lr["optimizer"]["lr"] = lr
                    train["s6_{}-{}-lr{:g}_w1000_seed0".format(net, kind, lr)] = config_lr

    # Step 6b: EV-FlowNet with the decayed time surface built from the window only (tau = 20 ms), as a control
    # for the carry-over. OD2 monitoring added for the reset sweep (tsv20 from epoch 100 onward).
    config = train_config("evflownet-cnt", 1000, 0, "step6")
    step6_input(config, "tsv20")
    config["validation_extra"] = {"od2": copy.deepcopy(VALIDATION_OD2)}
    config["collapse"] = copy.deepcopy(STEP6_COLLAPSE)
    monitor_aee(config)
    train["s6_evflownet-tsv20_w1000_seed0"] = config

    # Reset TS sweep: continue tsv20 to 200 with --resume and --n_epochs 200.
    # Match its displacement head and training settings for the three new runs.
    for tag, taus in [("tsv5", [5]), ("tsv80", [80]), ("tsvm", STEP6_TAUS_MS)]:
        reset = copy.deepcopy(train["s6_evflownet-tsv20_w1000_seed0"])
        reset["model"].update(num_bins=2 * len(taus), ts_taus=[t / 1000.0 for t in taus])
        reset["loader"]["n_epochs"] = 200
        train["s6_evflownet-{}_w1000_seed0".format(tag)] = reset

    # Reset the input time surface each window. The ConvGRU state still follows the sequence.
    for tag in ("tsv5", "tsv20", "tsv80", "tsvm"):
        for lr in STEP6_GRU_LRS:
            config = copy.deepcopy(train[f"s6_evflownet-{tag}_w1000_seed0"])
            config["model"]["name"] = MODELS[STEP6_NETS["gru-evflownet"]][0]
            config["optimizer"]["lr"] = lr
            config["loader"]["n_epochs"] = 200
            train[f"s6_gru-evflownet-{tag}-lr{lr:g}_w1000_seed0"] = config

    # Step 6c: EV-FlowNet with the classic time surface (decay, kept across windows) and a velocity output:
    # the network predicts pixels per dt_ref = 14.37 ms (mean training window); the displacement over a
    # window is that times dt_input / dt_ref, in the loss and in the evaluation. Same as tsw5/20/80 otherwise.
    for tau in STEP6_TAUS_MS:
        config = train_config("evflownet-cnt", 1000, 0, "step6")
        step6_input(config, "tsw{}".format(tau))
        config["model"]["flow_dt_ref"] = STEP6_FLOW_DT_REF
        config["validation_extra"] = {"od2": copy.deepcopy(VALIDATION_OD2)}
        config["checkpoints"] = copy.deepcopy(STEP6_CHECKPOINTS)
        config["collapse"] = copy.deepcopy(STEP6_COLLAPSE)
        train["s6_evflownet-tsw{}-vel_w1000_seed0".format(tau)] = config

    # Step 6d: the three taus together as input channels (tau = 5, 20, 80 ms, kept across windows):
    # EV-FlowNet with the velocity output; ConvGRU (lr 5e-5) with the displacement and the velocity output
    for net, vel in [("evflownet", True), ("gru-evflownet", False), ("gru-evflownet", True)]:
        config = train_config(STEP6_NETS[net], 1000, 0, "step6")
        step6_input(config, "tsm")
        if vel:
            config["model"]["flow_dt_ref"] = STEP6_FLOW_DT_REF
        lr = ""
        if net == "gru-evflownet":
            config["optimizer"]["lr"] = STEP6_GRU_LRS[0]
            lr = "-lr{:g}".format(STEP6_GRU_LRS[0])
        config["validation_extra"] = {"od2": copy.deepcopy(VALIDATION_OD2)}
        config["checkpoints"] = copy.deepcopy(STEP6_CHECKPOINTS)
        config["collapse"] = copy.deepcopy(STEP6_COLLAPSE)
        train["s6_{}-tsm{}{}_w1000_seed0".format(net, "-vel" if vel else "", lr)] = config
    # Step 6e: the velocity output for the window-normalized inputs (voxel, count, TS without decay), EV-FlowNet.
    # They show the displacement of the window but not its duration, so velocity should not help (converse test)
    for kind in ["voxel5", "cnt", "tsn"]:
        config = train_config(STEP6_NETS["evflownet"], 1000, 0, "step6")
        step6_input(config, kind)
        config["model"]["flow_dt_ref"] = STEP6_FLOW_DT_REF
        config["validation_extra"] = {"od2": copy.deepcopy(VALIDATION_OD2)}
        config["checkpoints"] = copy.deepcopy(STEP6_CHECKPOINTS)
        config["collapse"] = copy.deepcopy(STEP6_COLLAPSE)
        train["s6_evflownet-{}-vel_w1000_seed0".format(kind)] = config
    # the time surface reset at each window (tau = 20 ms) with the velocity output: with s6_evflownet-tsw20(-vel)
    # and s6_evflownet-tsv20, a 2 x 2 of carry-over (yes / no) x output (displacement / velocity)
    config = train_config(STEP6_NETS["evflownet"], 1000, 0, "step6")
    step6_input(config, "tsv20")
    config["model"]["flow_dt_ref"] = STEP6_FLOW_DT_REF
    config["validation_extra"] = {"od2": copy.deepcopy(VALIDATION_OD2)}
    config["checkpoints"] = copy.deepcopy(STEP6_CHECKPOINTS)
    config["collapse"] = copy.deepcopy(STEP6_COLLAPSE)
    train["s6_evflownet-tsv20-vel_w1000_seed0"] = config
    # ConvGRU with one tau (80 ms, its best with the displacement output) and the velocity output: separates the
    # effect of the velocity output from that of the three taus in s6_gru-evflownet-tsm-vel
    config = train_config(STEP6_NETS["gru-evflownet"], 1000, 0, "step6")
    step6_input(config, "tsw80")
    config["model"]["flow_dt_ref"] = STEP6_FLOW_DT_REF
    config["optimizer"]["lr"] = STEP6_GRU_LRS[0]
    config["validation_extra"] = {"od2": copy.deepcopy(VALIDATION_OD2)}
    config["checkpoints"] = copy.deepcopy(STEP6_CHECKPOINTS)
    config["collapse"] = copy.deepcopy(STEP6_COLLAPSE)
    train["s6_gru-evflownet-tsw80-vel-lr{:g}_w1000_seed0".format(STEP6_GRU_LRS[0])] = config

    # Step 7: parametric flow in the spirit of EV-LayerSegNet. The UNet predicts K soft masks and the pooled
    # bottleneck K affine motions; flow = sum_k mask_k * affine_k (models/model.py, AffineFlowHead). Same
    # CMax loss. Pilot on the best displacement (voxel) and velocity (TS, tau = 5 ms) inputs, K = 1, 2 and 4.
    for kind, vel, ks in [("voxel5", False, STEP7_AFFINE_K), ("tsw5", True, STEP7_AFFINE_K), ("tsm", True, [4])]:
        for k in ks:
            config = train_config("evflownet-cnt", 1000, 0, "step7")
            step6_input(config, kind)
            if vel:
                config["model"]["flow_dt_ref"] = STEP6_FLOW_DT_REF
            config["model"].update(flow_head="affine", affine_k=k)
            config["validation_extra"] = {"od2": copy.deepcopy(VALIDATION_OD2)}
            config["checkpoints"] = copy.deepcopy(STEP6_CHECKPOINTS)
            config["collapse"] = copy.deepcopy(STEP6_COLLAPSE)
            train["s7_evflownet-{}{}-aff{}_w1000_seed0".format(kind, "-vel" if vel else "", k)] = config
    # more motions (K = 8, masks) and a quadratic motion model (12 parameters) without (K = 1) and with masks (K = 8)
    for head, k, tag in [("affine", 8, "aff8"), ("quadratic", 1, "quad1"), ("quadratic", 8, "quad8")]:
        config = train_config("evflownet-cnt", 1000, 0, "step7")
        step6_input(config, "voxel5")
        config["model"].update(flow_head=head, affine_k=k)
        config["validation_extra"] = {"od2": copy.deepcopy(VALIDATION_OD2)}
        config["checkpoints"] = copy.deepcopy(STEP6_CHECKPOINTS)
        config["collapse"] = copy.deepcopy(STEP6_COLLAPSE)
        train["s7_evflownet-voxel5-{}_w1000_seed0".format(tag)] = config

    # One global affine displacement with the same input as the dense reset 5 ms baseline.
    config = copy.deepcopy(train["s6_evflownet-tsv5_w1000_seed0"])
    config["experiment"] = "step7"
    config["model"].update(flow_head="affine", affine_k=1)
    train["s7_evflownet-tsv5-aff1_w1000_seed0"] = config

    # Give the two step 6 models the time span missing from their input. Keep output units unchanged.
    for condition in ("voxel5-vel", "tsw20"):
        base = "evflownet-{}_w1000_seed0".format(condition)
        config = copy.deepcopy(train["s6_" + base])
        config["experiment"] = "step8"
        config["model"]["input_dt_ref"] = STEP6_FLOW_DT_REF
        config["loader"]["n_epochs"] = 200
        monitor_aee(config)
        train["s8_evflownet-{}-dt_w1000_seed0".format(condition)] = config

    # Step 9: same backbone, seed and reset multi-tau inputs as the displacement baseline.
    config = copy.deepcopy(train["s6_evflownet-tsvm_w1000_seed0"])
    config["experiment"] = "step9"
    config["model"]["hebbian"] = {"rate": 0.01, "mix": 0.25}
    train["s9_evflownet-tsvm-hebb_w1000_seed0"] = config
    for mode in ("temporal", "spatial", "pixelwise", "pixelwise-spatiotemporal", "global-adaptive"):
        variant = copy.deepcopy(config)
        variant["model"]["hebbian"]["mode"] = mode
        train[f"s9_evflownet-tsvm-hebb-{mode}_w1000_seed0"] = variant

    # Same final TS, two-channel encoder and window-level supervision for both arms.
    for tag, plastic in (("learnable-mixing", False), ("differentiable-hebbian", True)):
        variant = copy.deepcopy(train["s6_evflownet-tsvm_w1000_seed0"])
        variant["experiment"] = "step9"
        variant["model"]["trace_fusion"] = {"plastic": plastic, "steps": 4}
        train[f"s9_evflownet-tsvm-{tag}_w1000_seed0"] = variant

    # Single extension of the within-window differentiable Hebbian model.
    lagged = copy.deepcopy(train["s9_evflownet-tsvm-differentiable-hebbian_w1000_seed0"])
    lagged["model"]["trace_fusion"]["lagged_spatial"] = True
    train["s9_evflownet-tsvm-hebb-lagged-spatial_w1000_seed0"] = lagged
    # Three reset scales per polarity become one weighted plane per polarity.
    fused = copy.deepcopy(config)
    fused["model"]["hebbian"].update(mode="pixelwise-fused2", mix=1.0)
    train["s9_evflownet-tsvm-hebb-pixelwise-fused2_w1000_seed0"] = fused

    # MVSEC with ground truth, as in the paper (configs/eval_MVSEC.yml without the display).
    # The paper has no validation set: training uses UZH-FPV only and MVSEC is used for evaluation only.
    evals["eval_mvsec_dt1"] = eval_config("${EVFLOW_DATA}/MVSEC/", "gtflow_dt1", 1, 15000, ["AEE"], [256, 256], 128)
    evals["eval_mvsec_dt4"] = eval_config("${EVFLOW_DATA}/MVSEC/", "gtflow_dt4", 0.25, 15000, ["AEE"], [256, 256], 128)
    # validation AEE: a segment of outdoor_day2 (MVSEC training sequence) with ground truth, cut by
    # tools/trim_h5.py into ${EVFLOW_DATA}/OD2/ (suite OD2_dt1, never the test sequences)
    evals["eval_od2_dt1"] = eval_config("${EVFLOW_DATA}/OD2/", "gtflow_dt1", 1, 15000, ["AEE"], [256, 256], 128)

    # datasets without ground truth, as in the paper (configs/eval_ECD.yml, configs/eval_HQF.yml)
    for name in ["ECD", "HQF"]:
        evals["eval_" + name.lower()] = eval_config(
            "${EVFLOW_DATA}/" + name + "/", "events", 15000, 15000, ["FWL", "RSAT"], [180, 240], 128
        )

    # AffineObjects test set: metrics over the 50k events used to test EV-LayerSegNet
    for window in [10000, 50000]:
        evals["eval_affine_w{}".format(window)] = eval_config(
            "${AFFINE_DATA}/test/recordings_h5/", "events", window, 50000, ["FWL", "RSAT"], [480, 640], 640
        )

    # Steps 10–11. Preserve full per-window event sums and train only
    # the designated affine-depth controls alongside the dense models.
    variants = [("ts5", "tsv5"), ("ts20", "tsv20"), ("ts80", "tsv80"),
                ("multi", "tsvm"), ("miconi", "tsvm"), ("spatial", "tsvm"),
                ("voxel5", "tsv5")]
    number = 0
    for tag, source in variants:
        for head in (("ad1",) if tag == "voxel5" else ("dense", "ad1")):
            number += 1
            config = copy.deepcopy(train[f"s6_evflownet-{source}_w1000_seed0"])
            config["experiment"] = "step10"
            config["loader"]["n_epochs"] = 200
            config["checkpoints"] = {"epochs": [199]}
            model = config["model"]
            if tag == "voxel5":
                for key in list(model):
                    if key.startswith("ts_"):
                        del model[key]
                model.update(encoding="voxel", num_bins=5)
            else:
                model["ts_accumulate"] = True
            if tag in ("miconi", "spatial"):
                mode = "plastic" if tag == "miconi" else "spatial_fixed"
                model["trace_fusion"] = {mode: True, "steps": 4}
            if head == "ad1":
                model.update(flow_head="affine_depth", affine_k=1)
            key = f"s10_{number:02d}_evflownet-{tag}-{head}_w1000_seed0"
            train[key] = config
            if number in (6, 10):
                stabilized = copy.deepcopy(config)
                stabilized["experiment"] = "step11"
                stabilized["model"]["depth_gn_zero"] = True
                train[key.replace("s10_", "s11_").replace("ad1_", "ad1-gn0_")] = stabilized

                # S12 changes only how the global coefficients and inverse depth interact.
                separate = copy.deepcopy(stabilized)
                separate["experiment"] = "step12"
                separate["model"]["depth_composition"] = "separate_translation"
                train[key.replace("s10_", "s12_").replace("ad1_", "ad1-separate_")] = separate

                # S13 keeps S12's motion head and only changes the training objective.
                tv = copy.deepcopy(separate)
                tv["experiment"] = "step13"
                tv["loss"]["depth_tv_weight"] = 0.005
                train[key.replace("s10_", "s13_").replace("ad1_", "ad1-tv_")] = tv

    # S14: channel-matched dense controls. No memory across event windows.
    for i, rule in enumerate(("static", "pixel", "spatial", "oja"), 1):
        cfg = copy.deepcopy(train["s10_07_evflownet-multi-dense_w1000_seed0"])
        cfg["experiment"] = "step14"
        cfg["checkpoints"]["epochs"] = [19, 49, 99, 149, 199]
        cfg["model"]["trace_fusion"] = {"steps": 4, "lateral": rule}
        train[f"s14_{i:02d}_evflownet-multi-{rule}_w1000_seed0"] = cfg

    # S15: S12 reference, residual parallax, residual + lower-frequency logits.
    for i, (src, tag) in enumerate(((13, "voxel5"), (4, "ts20"))):
        for j, mode in enumerate(("separate", "centered", "smooth")):
            cfg = copy.deepcopy(train[f"s10_{src:02d}_evflownet-{tag}-ad1_w1000_seed0"])
            cfg["experiment"] = "step15"
            cfg["checkpoints"]["epochs"] = [19, 49, 99, 149, 199]
            cfg["model"].update(depth_gn_zero=True,
                                depth_composition="centered" if j else "separate_translation")
            if j == 2:
                cfg["model"]["depth_pool"] = 4
            train[f"s15_{3*i+j+1:02d}_evflownet-{tag}-ad1-{mode}_w1000_seed0"] = cfg

    # S16: only change the alignment of the two factors in S14 Spatial.
    lag = copy.deepcopy(train["s14_03_evflownet-multi-spatial_w1000_seed0"])
    lag["experiment"] = "step16"
    lag["model"]["trace_fusion"]["lateral"] = "lagpair"
    train["s16_01_evflownet-multi-lagpair_w1000_seed0"] = lag

    # S17: S15 centered with the three translation corrections held at zero.
    for i, (src, tag) in enumerate(((2, "voxel5"), (5, "ts20")), 1):
        tied = copy.deepcopy(train[f"s15_{src:02d}_evflownet-{tag}-ad1-centered_w1000_seed0"])
        tied["experiment"] = "step17"
        tied["model"]["depth_composition"] = "legacy"
        train[f"s17_{i:02d}_evflownet-{tag}-ad1-tied_w1000_seed0"] = tied

    # S18: keep S17 inputs and heads, change only the six-coefficient motion basis.
    for i, tag in enumerate(("voxel5", "ts20"), 1):
        angular = copy.deepcopy(train[f"s17_{i:02d}_evflownet-{tag}-ad1-tied_w1000_seed0"])
        angular["experiment"] = "step18"
        angular["model"]["depth_composition"] = "angular"
        train[f"s18_{i:02d}_evflownet-{tag}-ad1-angular_w1000_seed0"] = angular

    # S19: remove only the neighbourhood average from S14 Oja.
    pixel_oja = copy.deepcopy(train["s14_04_evflownet-multi-oja_w1000_seed0"])
    pixel_oja["experiment"] = "step19"
    pixel_oja["model"]["trace_fusion"]["lateral"] = "pixel_oja"
    train["s19_01_evflownet-multi-pixel-oja_w1000_seed0"] = pixel_oja

    # S20: compare within-scale change energy to S14 Pixel cross-scale products.
    diagonal = copy.deepcopy(train["s14_02_evflownet-multi-pixel_w1000_seed0"])
    diagonal["experiment"] = "step20"
    diagonal["model"]["trace_fusion"]["lateral"] = "diagonal"
    train["s20_01_evflownet-multi-diagonal_w1000_seed0"] = diagonal
    # S21: learn the spatial kernels immediately before S14's local update.
    conv_oja = copy.deepcopy(train["s14_04_evflownet-multi-oja_w1000_seed0"])
    conv_oja["experiment"] = "step21"
    conv_oja["model"]["trace_fusion"]["lateral"] = "conv_oja"
    train["s21_01_evflownet-multi-conv-oja_w1000_seed0"] = conv_oja
    # S22 completes the fixed/learned spatial filter x pair/Oja comparison.
    conv_pair = copy.deepcopy(conv_oja)
    conv_pair["experiment"] = "step22"
    conv_pair["model"]["trace_fusion"]["lateral"] = "conv_pair"
    train["s22_01_evflownet-multi-conv-pair_w1000_seed0"] = conv_pair
    # S23: fill the five remaining motion heads, preserving the three input pipelines.
    for i, (source, tag, depth) in enumerate((
        ("s21_01", "conv-oja-ad1", True), ("s21_01", "conv-oja-aff1", False),
        ("s10_09", "miconi-aff1", False), ("s10_07", "multi-ad1", True),
        ("s10_07", "multi-aff1", False),
    ), 1):
        base, = [v for k, v in train.items() if k.startswith(source + "_")]
        run = copy.deepcopy(base)
        run["experiment"] = "step23"
        run["model"].update(flow_head="affine_depth" if depth else "affine", affine_k=1)
        if depth:
            run["model"].update(depth_gn_zero=True, depth_composition="legacy")
        run["checkpoints"]["epochs"] = [19, 49, 99, 149, 199]
        train[f"s23_{i:02d}_evflownet-{tag}_w1000_seed0"] = run
    # S24 retries only the two S23 runs with input-independent coefficients.
    for i, tag in enumerate(("conv-oja", "miconi"), 1):
        base = train[f"s23_{i+1:02d}_evflownet-{tag}-aff1_w1000_seed0"]
        run = copy.deepcopy(base)
        run["experiment"] = "step24"
        run["model"]["leaky_affine_output"] = True
        train[f"s24_{i:02d}_evflownet-{tag}-aff1-leaky_w1000_seed0"] = run
    # S25 changes only the first residual output relative to S24_01.
    both = copy.deepcopy(train["s24_01_evflownet-conv-oja-aff1-leaky_w1000_seed0"])
    both["experiment"] = "step25"
    both["model"]["leaky_affine_output"] = "all"
    train["s25_01_evflownet-conv-oja-aff1-leaky-both_w1000_seed0"] = both
    # S26: one change per run relative to the S21 or S17 Voxel baseline.
    for i, (tag, change) in enumerate([
        ("eta05", {"eta": 0.5}), ("competition", {"competition_beta": 10.0}),
        ("relative", {}),
    ], 1):
        run = copy.deepcopy(conv_oja)
        run["experiment"] = "step26"
        run["model"]["trace_fusion"].update(change)
        if tag == "relative":
            run["model"].update(ts_mode="rel", ts_taus=[0.25, 1.0, 4.0])
        train[f"s26_{i:02d}_evflownet-conv-oja-{tag}_w1000_seed0"] = run
    for i, grid in enumerate((2, 4), 4):
        run = copy.deepcopy(train["s17_01_evflownet-voxel5-ad1-tied_w1000_seed0"])
        run["experiment"] = "step26"
        run["model"]["affine_grid"] = grid
        train[f"s26_{i:02d}_evflownet-voxel5-ad1-grid{grid}_w1000_seed0"] = run
    return train, evals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()

    train, evals = build()
    if not args.list:
        os.makedirs(OUT, exist_ok=True)
        for fname in os.listdir(OUT):
            if fname.endswith(".yml"):
                os.remove(os.path.join(OUT, fname))
        for name, config in {**train, **evals}.items():
            with open(os.path.join(OUT, name + ".yml"), "w") as fid:
                fid.write("# Generated by experiments/matrix.py - do not edit by hand.\n")
                yaml.safe_dump(config, fid, sort_keys=False)

    print("{:44s} {:20s} {:6s} {:>4s} {:>7s} {:>7s} {:>8s} {:>5s}".format(
        "config", "model", "input", "bins", "window", "loss", "lr", "batch"))
    for name, config in train.items():
        print("{:44s} {:20s} {:6s} {:>4d} {:>7d} {:>7d} {:>8.0e} {:>5d}".format(
            name,
            config["model"]["name"],
            config["model"]["encoding"],
            config["model"]["num_bins"],
            config["data"]["window"],
            config["data"]["window_loss"],
            config["optimizer"]["lr"],
            config["loader"]["batch_size"],
        ))
    print("\n{} training configs, {} evaluation configs{}".format(
        len(train), len(evals), "" if args.list else " written to configs/exp/"))


if __name__ == "__main__":
    main()
