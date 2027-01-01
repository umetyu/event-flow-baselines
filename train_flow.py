import argparse
import copy
import os
import random
import time

import numpy as np

import mlflow
import torch
import yaml
from torch.optim import *

from configs.parser import YAMLParser
from dataloader.h5 import H5Loader
from loss.flow import AEE, EventWarping
from loss.depth_tv import depth_tv, window_tv
from models.model import (
    FireNet,
    RNNFireNet,
    LeakyFireNet,
    FireFlowNet,
    LeakyFireFlowNet,
    E2VID,
    EVFlowNet,
    RecEVFlowNet,
    LeakyRecEVFlowNet,
    RNNRecEVFlowNet,
)
from models.model import (
    LIFFireNet,
    PLIFFireNet,
    ALIFFireNet,
    XLIFFireNet,
    LIFFireFlowNet,
    SpikingRecEVFlowNet,
    PLIFRecEVFlowNet,
    ALIFRecEVFlowNet,
    XLIFRecEVFlowNet,
)
from utils.gradients import get_grads
from utils.utils import load_model, resolve_tracking_uri, save_csv, save_diff, save_model, model_input, velocity_to_window
from utils.visualization import Visualization


def build_validation_config(config, val=None):
    """
    Config of a validation pass, or None. The validation data is read with the training pipeline
    (same windows, same loss) but without augmentation. The saved model.pth stays the weights of the
    lowest training loss (as in the paper's code); with a "checkpoints" block, the weights of the lowest
    loss on each validation set are kept in addition (checkpoints/val_best.pth, val_<name>_best.pth).
    """

    val = config.get("validation", None) if val is None else val
    if not val or not val.get("enabled", False):
        return None
    config_val = copy.deepcopy(config)
    path = os.path.expandvars(val["path"])
    if "$" in path:
        raise ValueError("Environment variable not set in validation path: " + path)
    config_val["data"]["path"] = path
    config_val["loader"]["resolution"] = list(val.get("resolution", config["loader"]["resolution"]))
    config_val["loader"]["batch_size"] = int(val.get("batch_size", config["loader"]["batch_size"]))
    config_val["loader"]["augment"] = []
    config_val["loader"]["augment_prob"] = []
    config_val["vis"]["enabled"] = False
    config_val["vis"]["verbose"] = False
    return config_val


def build_validation_sets(config):
    """
    :return: list of (metric name, checkpoint name, config) for "validation" (val_loss, val_best) and
    every entry <name> of "validation_extra" (val_loss_<name>, val_<name>_best)
    """

    sets = []
    config_val = build_validation_config(config)
    if config_val is not None:
        sets.append(("val_loss", "val_best", config_val))
    for name, val in (config.get("validation_extra", None) or {}).items():
        config_val = build_validation_config(config, val)
        if config_val is not None:
            sets.append(("val_loss_" + name, "val_{}_best".format(name), config_val))
    # Reuse the evaluation suite including event mask settings, GT timing and flow units.
    for metric, path in config.get("epoch_aee", {}).items():
        with open(path) as fid:
            suite = yaml.safe_load(fid)
        if (suite["data"]["mode"] != "gtflow_dt1" or suite["data"]["window"] != 1
                or suite["loader"]["batch_size"] != 1 or suite["metrics"]["name"] != ["AEE"]):
            raise ValueError("epoch_aee requires a full dt1 window and batch size one")
        config_val = copy.deepcopy(config)
        for key, values in suite.items():
            config_val.setdefault(key, {}).update(values)
        config_val["data"]["path"] = YAMLParser.expand(config_val["data"]["path"])
        sets.append((metric, None, config_val))  # monitoring only, never used for weight selection
    return sets


def validate(model, config_val, device):
    """
    Average CMax loss per sample or dt1 AEE averaged over sequences. The random number
    generators and the recurrent states of the model are restored afterwards, so the validation
    pass does not change the training run.
    """

    rng_state = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        states = model.states
    except AttributeError:
        states = None
    model.eval()

    data = H5Loader(config_val, config_val["model"]["num_bins"], config_val["model"]["round_encoding"])
    dataloader = torch.utils.data.DataLoader(
        data, drop_last=True, batch_size=config_val["loader"]["batch_size"], collate_fn=data.custom_collate
    )
    is_aee = config_val["data"]["mode"] == "gtflow_dt1"
    if is_aee:
        loss_function = AEE(config_val, device, flow_scaling=config_val["metrics"]["flow_scaling"])
        by_sequence = [[] for _ in data.files]
    else:
        loss_function = EventWarping(config_val, device)
    model.reset_states()

    total, samples, done = 0.0, 0, False
    with torch.no_grad():
        while not done:
            for inputs in dataloader:
                if data.new_seq:
                    data.new_seq = False
                    loss_function.reset()
                    model.reset_states()
                if data.seq_num >= len(data.files):
                    done = True
                    break
                x = model(model_input(inputs, config_val["model"], device), inputs["event_cnt"].to(device))
                x = velocity_to_window(x, inputs, config_val["model"].get("flow_dt_ref", 0), device)
                if is_aee:
                    # AEE.num_events is infinite: eval_flow scores every valid dt1 interval.
                    if inputs["dt_gt"].item() > 0 and inputs["dt_input"].item() > 0:
                        loss_function.event_flow_association(x["flow"], inputs)
                        aee, _ = loss_function()
                        by_sequence[data.seq_num].append(aee.item())
                        loss_function.reset()
                    continue
                loss_function.event_flow_association(
                    x["flow"],
                    inputs["event_list"].to(device),
                    inputs["event_list_pol_mask"].to(device),
                    inputs["event_mask"].to(device),
                )
                if loss_function.num_events >= config_val["data"]["window_loss"]:
                    if config_val["loss"]["overwrite_intermediate"]:
                        loss_function.overwrite_intermediate_flow(x["flow"])
                    total += loss_function().item()
                    samples += config_val["loader"]["batch_size"]
                    loss_function.reset()
    for f in data.open_files:
        f.close()

    model.train()
    model.reset_states()
    if states is not None:
        model.states = states
    random.setstate(rng_state[0])
    np.random.set_state(rng_state[1])
    torch.set_rng_state(rng_state[2])
    if cuda_state is not None:
        torch.cuda.set_rng_state_all(cuda_state)
    if is_aee:
        if not all(by_sequence):
            raise ValueError("No valid dt1 sample for at least one sequence")
        return float(np.mean([np.mean(values) for values in by_sequence]))
    if samples == 0:
        print("WARNING: no validation sample in {} (fewer events than window_loss?)".format(config_val["data"]["path"]))
        return float("nan")
    return total / samples


def checkpoint_epoch(epoch, config):
    """
    Whether to keep the weights after this epoch (config "checkpoints": every epoch below `dense`, the
    epochs in `epochs`, every `every` epochs, and the last epoch). Off without the config block.
    """

    ckpt = config.get("checkpoints", None)
    if not ckpt:
        return False
    dense, every = int(ckpt.get("dense", 0)), int(ckpt.get("every", 0))
    last = epoch == config["loader"]["n_epochs"] - 1
    listed = epoch in [int(e) for e in ckpt.get("epochs", [])]
    return epoch < dense or listed or (every > 0 and (epoch + 1) % every == 0) or last


def save_train_state(model, optimizer, epoch, best_loss, best_val_loss):
    """
    Full training state after `epoch` (overwritten every epoch), so that a run can be continued with
    --resume (e.g. from 100 to 200 epochs): weights, optimizer moments, epoch, best losses, RNG states.
    """

    path = os.path.join(mlflow.get_artifact_uri().replace("file://", ""), "checkpoints")
    os.makedirs(path, exist_ok=True)
    state = {
        "epoch": epoch,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "best_loss": best_loss,
        "best_val_loss": best_val_loss,
        "rng": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
    }
    tmp = os.path.join(path, "last_state.pth.tmp")
    torch.save(state, tmp)
    os.replace(tmp, os.path.join(path, "last_state.pth"))


def find_resume_run(path_mlflow, key):
    """
    :return: (run_id, run folder) of the run with this id or name (the most recent one if several)
    """

    import glob

    root = path_mlflow.replace("file://", "") if path_mlflow else "mlruns"
    found = []
    for tag in glob.glob(os.path.join(root, "*", "*", "tags", "mlflow.runName")):
        run_dir = os.path.dirname(os.path.dirname(tag))
        if os.path.basename(os.path.dirname(run_dir)) in (".trash", "models"):
            continue
        if os.path.basename(run_dir) == key or open(tag).read().strip() == key:
            found.append(run_dir)
    if not found:
        raise SystemExit("--resume: no run {} in {}".format(key, root))
    run_dir = max(found, key=lambda d: os.path.getmtime(os.path.join(d, "meta.yaml")))
    return os.path.basename(run_dir), run_dir


def update_ts_stats(stats, inputs, config, num_passes=500):
    """
    Accumulates, per time constant, the mean |value| and the share of pixels above 0.05 and 0.95 over
    the pixels that have had at least one event, plus the input window duration; prints them once.
    """

    surface = inputs["event_voxel"].abs()
    seen = (surface.sum(dim=1, keepdim=True) > 0).float()
    n = seen.sum().clamp(min=1)
    for key, value in [
        ("mean", (surface * seen).sum(dim=(0, 2, 3)) / n),
        ("above_0.05", ((surface > 0.05).float() * seen).sum(dim=(0, 2, 3)) / n),
        ("above_0.95", ((surface > 0.95).float() * seen).sum(dim=(0, 2, 3)) / n),
    ]:
        stats[key] = stats.get(key, 0) + value
    stats["dt_input"] = stats.get("dt_input", 0) + inputs["dt_input"].float().mean().item()
    stats["passes"] += 1
    if stats["passes"] == num_passes:
        print("time surface statistics over {} passes (pixels with events so far; mode {}, memory {}):".format(
            num_passes, config["model"].get("ts_mode", "exp"), config["model"].get("ts_memory", True)))
        print("  input window: {:.2f} ms on average".format(1000 * stats["dt_input"] / num_passes))
        taus = config["model"].get("ts_taus", None) or [float("inf")]  # ts_mode norm: no decay, no tau
        split = config["model"].get("ts_split_polarity", False)
        labels = (["pos"] * len(taus) + ["neg"] * len(taus)) if split else [""] * len(taus)
        for i, (tau, label) in enumerate(zip(list(taus) * (2 if split else 1), labels)):
            tau_label = ("{:g} x dt".format(tau) if config["model"].get("ts_mode") == "rel"
                         else "{:7.1f} ms".format(1000 * tau))
            print(
                "  tau {} {:3s} | mean |value| {:.3f} | >0.05 {:.3f} | >0.95 {:.3f}".format(
                    tau_label,
                    label,
                    stats["mean"][i].item() / num_passes,
                    stats["above_0.05"][i].item() / num_passes,
                    stats["above_0.95"][i].item() / num_passes,
                )
            )
        return None
    return stats


def train(args, config_parser):
    mlflow.set_tracking_uri(resolve_tracking_uri(args.path_mlflow))

    # configs
    config = config_parser.config
    if config["data"]["mode"] == "frames":
        print("Config error: Training pipeline not compatible with frames mode.")
        raise AttributeError

    # log config
    resume_dir = None
    if args.n_epochs:
        config["loader"]["n_epochs"] = args.n_epochs
    if args.resume:
        # continue a run in place: same MLflow run, metrics continue at the next epoch
        resume_id, resume_dir = find_resume_run(args.path_mlflow, args.resume)
        loss_file = os.path.join(resume_dir, "metrics", "loss")
        logged = [int(line.split()[2]) for line in open(loss_file) if line.strip()] if os.path.isfile(loss_file) else []
        if logged and max(logged) + 1 >= config["loader"]["n_epochs"]:
            raise SystemExit("--resume: {} already has {} epochs; set --n_epochs higher".format(args.resume, max(logged) + 1))
        mlflow.start_run(run_id=resume_id)
        mlflow.set_tag("resumed_to_epochs", str(config["loader"]["n_epochs"]))
    else:
        mlflow.set_experiment(config["experiment"])
        mlflow.start_run(run_name=args.run_name if args.run_name else None)
        mlflow.log_params(config)
        mlflow.log_param("prev_runid", args.prev_runid)
    config = config_parser.combine_entries(config)
    print("MLflow dir:", mlflow.active_run().info.artifact_uri[:-9])
    print("MLflow run ID:", mlflow.active_run().info.run_id, flush=True)

    # log git diff
    save_diff("train_diff.txt")

    # MLflow draws from Python's global random generator (run names, experiment ids) a number of
    # times that depends on the state of the tracking folder. Seed again here so that the sequence
    # order, the augmentation and the weight initialization depend on loader.seed only.
    config_parser.init_seeds()

    # initialize settings
    device = config_parser.device
    kwargs = config_parser.loader_kwargs

    # visualization tool
    if config["vis"]["enabled"]:
        vis = Visualization(config)

    # data loader
    data = H5Loader(config, config["model"]["num_bins"], config["model"]["round_encoding"])
    dataloader = torch.utils.data.DataLoader(
        data,
        drop_last=True,
        batch_size=config["loader"]["batch_size"],
        collate_fn=data.custom_collate,
        worker_init_fn=config_parser.worker_init_fn,
        **kwargs,
    )

    # loss function
    loss_function = EventWarping(config, device)

    # optional validation pass after every epoch (monitoring only)
    val_sets = build_validation_sets(config)
    for metric, _, config_val in val_sets:
        print("validation data ({}): {}".format(metric, config_val["data"]["path"]), flush=True)

    # model initialization and settings
    model = eval(config["model"]["name"])(config["model"].copy()).to(device)
    model = load_model(args.prev_runid, model, device, strict=args.prev_runid != "")
    if not args.resume:
        mlflow.log_param("n_params", sum(p.numel() for p in model.parameters() if p.requires_grad))
    model.train()

    # optimizers
    optimizer = eval(config["optimizer"]["name"])(model.parameters(), lr=config["optimizer"]["lr"])
    optimizer.zero_grad()

    affine_meter = None
    if getattr(model, "leaky_affine_output", False) or getattr(model, "affine_grid", 1) > 1:
        from models.affine_meter import AffineMeter
        affine_meter = AffineMeter()
    depth_meter = None
    if getattr(model, "depth_gn_zero", False):
        from models.depth_meter import DepthMeter
        depth_meter = DepthMeter()

    # simulation variables
    tv_weight = float(config["loss"].get("depth_tv_weight", 0.0))
    if not np.isfinite(tv_weight) or tv_weight < 0:
        raise ValueError("depth_tv_weight must be finite and nonnegative")
    if tv_weight and config["model"].get("flow_head") != "affine_depth":
        raise ValueError("Depth TV requires the affine_depth model")
    tv_terms = []
    tv_sum = 0.
    train_loss = 0
    best_loss = 1.0e6
    best_val_loss = {metric: 1.0e6 for metric, _, _ in val_sets}
    from models.trace_fusion import SaturationMeter
    meter=getattr(model,"hebbian",None)
    meter=meter if isinstance(meter,SaturationMeter) else None
    if meter is not None:
        meter.monitor=True

    def flush_meter(split,epoch):
        if meter is None:
            return
        active,n95,n99,nonfinite=meter.take_counts()
        if nonfinite:
            raise FloatingPointError("non-finite fusion activations")
        if not active:
            return
        sat=n99/active
        mlflow.log_metric("sat99_"+split,sat,step=epoch)
        print("TANH",split,epoch+1,active,n95,n99,round(sat,7),flush=True)
        folder=os.environ.get("EVFLOW_METRICS_DIR")
        if folder and args.run_name:
            os.makedirs(folder,exist_ok=True)
            fn=os.path.join(folder,args.run_name+".tanh.csv")
            header=not os.path.exists(fn)
            with open(fn,"a") as f:
                if header:
                    print("epoch,split,active,n95,n99,fraction99",file=f)
                print(epoch+1,split,active,n95,n99,sat,sep=",",file=f)

    collapsed_epochs = 0

    if resume_dir is not None:
        ckpt_dir = os.path.join(resume_dir, "artifacts", "checkpoints")
        state_file = os.path.join(ckpt_dir, "last_state.pth")
        if os.path.isfile(state_file):
            state = torch.load(state_file, map_location=device, weights_only=False)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            best_loss = state["best_loss"]
            best_val_loss.update(state["best_val_loss"])
            random.setstate(state["rng"]["python"])
            np.random.set_state(state["rng"]["numpy"])
            torch.set_rng_state(state["rng"]["torch"].cpu())
            if state["rng"]["cuda"] is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([r.cpu() for r in state["rng"]["cuda"]])
            done_epoch = state["epoch"]
            print("resumed {} after epoch {} (full state)".format(args.resume, done_epoch), flush=True)
        else:
            # runs from before the full state was saved: last epoch checkpoint, new optimizer moments
            ckpts = sorted(f for f in os.listdir(ckpt_dir) if f.startswith("epoch_")) if os.path.isdir(ckpt_dir) else []
            loss_file = os.path.join(resume_dir, "metrics", "loss")
            if ckpts:
                done_epoch = int(ckpts[-1][len("epoch_"):-4])
                weights = os.path.join(ckpt_dir, ckpts[-1])
            else:
                # no epoch checkpoints left (deleted to save space): weights of the lowest training loss,
                # continued after the last logged epoch
                weights = os.path.join(resume_dir, "artifacts", "model", "data", "model.pth")
                if not os.path.isfile(weights):
                    raise SystemExit("--resume: no last_state.pth, epoch checkpoints or model.pth in " + resume_dir)
                done_epoch = max(logged) if logged else 0
            model.load_state_dict(torch.load(weights, map_location=device, weights_only=True))
            print("WARNING: no last_state.pth; resumed {} after epoch {} from {} with a new optimizer state".format(
                args.resume, done_epoch, os.path.relpath(weights, resume_dir)))
            mlflow.set_tag("resumed_without_optimizer_state", os.path.basename(weights))
            if os.path.isfile(loss_file):
                best_loss = min(float(line.split()[1]) for line in open(loss_file) if line.strip())
            for metric in best_val_loss:
                vfile = os.path.join(resume_dir, "metrics", metric)
                if os.path.isfile(vfile):
                    vals = [float(line.split()[1]) for line in open(vfile) if line.strip()]
                    best_val_loss[metric] = min(v for v in vals if v == v)
        data.epoch = done_epoch + 1
        if data.epoch >= config["loader"]["n_epochs"]:
            raise SystemExit("--resume: run already has {} epochs; set --n_epochs higher".format(data.epoch))
    end_train = False
    grads_w = []
    t_epoch = time.time()

    ts_stats = {"passes": 0} if config["model"].get("encoding", None) == "ts" else None

    # training loop
    data.shuffle()
    while True:
        for inputs in dataloader:

            if data.new_seq:
                data.new_seq = False

                tv_terms.clear()
                loss_function.reset()
                model.reset_states()
                optimizer.zero_grad()

            if data.seq_num >= len(data.files):
                epoch_time = time.time() - t_epoch
                epoch_loss = train_loss / (data.samples + 1)
                mlflow.log_metric("loss", epoch_loss, step=data.epoch)
                if tv_weight:
                    mean_tv = tv_sum / (data.samples + 1)
                    mlflow.log_metric("depth_tv", mean_tv, step=data.epoch)
                    mlflow.log_metric("weighted_depth_tv", tv_weight * mean_tv, step=data.epoch)
                    mlflow.log_metric("loss_without_tv", epoch_loss - tv_weight * mean_tv, step=data.epoch)
                    tv_sum = 0.
                    print("Depth TV", data.epoch+1, mean_tv, "weighted", tv_weight * mean_tv, flush=True)
                mlflow.log_metric("epoch_time_s", epoch_time, step=data.epoch)
                flush_meter("train",data.epoch)
                if affine_meter is not None:
                    affine_meter.flush(os.environ.get("EVFLOW_METRICS_DIR"), args.run_name, data.epoch+1)
                if depth_meter is not None:
                    depth_meter.flush(os.environ.get("EVFLOW_METRICS_DIR"), args.run_name, data.epoch+1)
                val_text = ""
                for metric, ckpt_name, config_val in val_sets:
                    steps = config.get("epoch_aee_steps", {}).get(metric)
                    if steps is not None and data.epoch not in steps:
                        continue
                    t_val = time.time()
                    val_loss = validate(model, config_val, device)
                    flush_meter(metric,data.epoch)
                    mlflow.log_metric(metric, val_loss, step=data.epoch)
                    val_text += " | {} {:.6f} ({:.0f} s)".format(metric, val_loss, time.time() - t_val)
                    if ckpt_name and config.get("checkpoints", None) and val_loss < best_val_loss[metric]:
                        # weights of the lowest loss on this validation set
                        with torch.no_grad():
                            save_model(model, ckpt_name)
                        best_val_loss[metric] = val_loss
                        val_text += " (best)"
                # MLflow remains the source of truth. A failed CSV export must not stop training.
                csv_dir = os.environ.get("EVFLOW_METRICS_DIR")
                if csv_dir and args.run_name:
                    try:
                        from tools.export_report_data import export_metrics

                        info = mlflow.active_run().info
                        run_dir = os.path.join(args.path_mlflow, info.experiment_id, info.run_id)
                        export_metrics(run_dir, args.run_name, csv_dir)
                    except Exception as exc:
                        print("WARNING: epoch CSV export failed: {}".format(exc), flush=True)
                print(
                    "Epoch {:04d} done | loss {:.6f} | {:.0f} s{}".format(
                        data.epoch, train_loss / (data.samples + 1), epoch_time, val_text
                    ),
                    flush=True,
                )
                t_epoch = time.time()

                with torch.no_grad():
                    if train_loss / (data.samples + 1) < best_loss:
                        save_model(model)
                        best_loss = train_loss / (data.samples + 1)
                    if checkpoint_epoch(data.epoch, config):
                        save_model(model, "epoch_{:04d}".format(data.epoch))
                    # collapse: CMax training can end in a state where every input gets the same large flow,
                    # events leave the image and the gradients vanish (loss stuck far above its minimum,
                    # identical validation loss). Stop instead of training on for hours (config "collapse").
                    # The full state of such epochs is not saved, so that --resume restarts from the last
                    # epoch before the collapse.
                    collapse = config.get("collapse", None)
                    bad = bool(collapse) and data.epoch > 0 and epoch_loss > float(collapse.get("factor", 1.5)) * best_loss
                    if not bad:
                        save_train_state(model, optimizer, data.epoch, best_loss, best_val_loss)
                    if collapse and data.epoch > 0:
                        collapsed_epochs = collapsed_epochs + 1 if bad else 0
                        if collapsed_epochs >= int(collapse.get("epochs", 2)):
                            mlflow.set_tag("collapsed", "epoch {}".format(data.epoch))
                            print("COLLAPSED: loss {:.4f} > {} x best {:.4f} for {} epochs; stopping".format(
                                epoch_loss, collapse.get("factor", 1.5), best_loss, collapsed_epochs), flush=True)
                            raise SystemExit(3)

                data.epoch += 1
                data.samples = 0
                train_loss = 0
                data.seq_num = data.seq_num % len(data.files)

                # save grads to file
                if config["vis"]["store_grads"]:
                    save_csv(grads_w, "grads_w.csv")
                    grads_w = []

                # finish training loop
                if data.epoch == config["loader"]["n_epochs"]:
                    end_train = True
                    break  # loader length is unrelated to the number of sequences per epoch

            # input statistics of the time surface channels over the first passes (sanity check of the time
            # constants: a channel that is ~0 or ~1 everywhere carries no information)
            if ts_stats is not None:
                ts_stats = update_ts_stats(ts_stats, inputs, config)

            # forward pass
            x = model(model_input(inputs, config["model"], device), inputs["event_cnt"].to(device))
            x = velocity_to_window(x, inputs, config["model"].get("flow_dt_ref", 0), device)

            # event flow association
            loss_function.event_flow_association(
                x["flow"],
                inputs["event_list"].to(device),
                inputs["event_list_pol_mask"].to(device),
                inputs["event_mask"].to(device),
            )

            if tv_weight:
                tv_terms.append(depth_tv(x["relative_inverse_depth"]))

            # backward pass
            if loss_function.num_events >= config["data"]["window_loss"]:

                # overwrite intermediate flow estimates with the final ones
                if config["loss"]["overwrite_intermediate"]:
                    loss_function.overwrite_intermediate_flow(x["flow"])

                # loss
                loss = loss_function()
                if tv_weight:
                    tv = window_tv(tv_terms)
                    loss = loss + tv_weight * tv
                    tv_sum += tv.detach().item()
                    tv_terms.clear()
                train_loss += loss.item()

                # update number of loss samples seen by the network
                data.samples += config["loader"]["batch_size"]

                loss.backward()
                if affine_meter is not None:
                    affine_meter.observe(model)
                if depth_meter is not None:
                    depth_meter.observe(model)

                # clip and save grads
                if config["loss"]["clip_grad"] is not None:
                    torch.nn.utils.clip_grad.clip_grad_norm_(model.parameters(), config["loss"]["clip_grad"])
                if config["vis"]["store_grads"]:
                    grads_w.append(get_grads(model.named_parameters()))

                optimizer.step()
                optimizer.zero_grad()

                # mask flow for visualization
                flow_vis = x["flow"][-1].clone()
                if model.mask and config["vis"]["enabled"] and config["loader"]["batch_size"] == 1:
                    flow_vis *= loss_function.event_mask

                model.detach_states()
                loss_function.reset()

                # visualize
                with torch.no_grad():
                    if config["vis"]["enabled"] and config["loader"]["batch_size"] == 1:
                        vis.update(inputs, flow_vis, None)

            # print training info
            if config["vis"]["verbose"]:
                print(
                    "Train Epoch: {:04d} [{:03d}/{:03d} ({:03d}%)] Loss: {:.6f}".format(
                        data.epoch,
                        data.seq_num,
                        len(data.files),
                        int(100 * data.seq_num / len(data.files)),
                        train_loss / (data.samples + 1),
                    ),
                    end="\r",
                )

        if end_train:
            break

    mlflow.end_run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/train_flow.yml",
        help="training configuration",
    )
    parser.add_argument(
        "--path_mlflow",
        default="",
        help="location of the mlflow ui",
    )
    parser.add_argument(
        "--prev_runid",
        default="",
        help="pre-trained model to use as starting point",
    )
    parser.add_argument(
        "--resume",
        default="",
        help="name or id of a run to continue in place (with --n_epochs higher than its current count)",
    )
    parser.add_argument("--n_epochs", type=int, default=0, help="override loader.n_epochs (e.g. 200 with --resume)")
    parser.add_argument(
        "--run_name",
        default="",
        help="human-readable name of the mlflow run",
    )
    args = parser.parse_args()

    # launch training
    train(args, YAMLParser(args.config))
