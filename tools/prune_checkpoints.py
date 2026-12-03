"""
Delete the per-epoch weights (artifacts/checkpoints/epoch_*.pth) of finished runs whose checkpoint
evaluation is already in results_inference/ or in results/runs.csv, to free space in the home quota.

Kept: model/data/model.pth (lowest training loss), checkpoints/val_*best.pth, checkpoints/last_state.pth,
the epochs given with --keep, every checkpoint of a run that still has a job in the queue, and every
checkpoint that has no evaluation newer than the weights.

    python tools/prune_checkpoints.py                 # dry run: lists what would be deleted
    python tools/prune_checkpoints.py --keep 0 9 49   # keep a few epochs for figures
    python tools/prune_checkpoints.py --delete
"""

import argparse
import csv
import glob
import os
import re
import subprocess
import sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from common import list_runs  # noqa: E402


def queued_names():
    """Run names with a job in the queue (training, eval-, ckpt- or valbest- jobs)."""
    try:
        out = subprocess.run(["squeue", "-u", os.environ.get("USER", ""), "-h", "-o", "%.300j"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        sys.exit("squeue failed: give the active runs with --active NAME ... (or --active none)")
    names = set()
    for line in out.split():
        names.add(re.sub(r"^(eval|ckpt|valbest)-", "", line.strip()))
    return names


def evaluated(path_results, run_id, checkpoint, weights):
    """Number of suites evaluated for this checkpoint after the weights were written."""
    count = 0
    for path in glob.glob(os.path.join(path_results, run_id, "eval_*.yml")):
        with open(path) as fid:
            done = yaml.safe_load(fid) or {}
        if (done.get("metrics", {}) or {}).get("checkpoint") != checkpoint:
            continue
        metrics = os.path.join(path_results, run_id, "metrics_{}.yml".format(os.path.basename(path)[5:-4]))
        if os.path.isfile(metrics) and os.path.getmtime(metrics) >= os.path.getmtime(weights):
            count += 1
    return count


def csv_checkpoints(path_csv):
    """(run_id, checkpoint) pairs with an evaluation in runs.csv (used when results_inference/<run> is gone)."""
    done = set()
    if os.path.isfile(path_csv):
        with open(path_csv, newline="") as fid:
            for row in csv.DictReader(fid):
                if "_ckpt-" in row["suite"]:
                    done.add((row["run_id"], row["suite"].split("_ckpt-", 1)[1]))
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--path_mlflow", default=os.path.join(ROOT, "mlruns"))
    parser.add_argument("--path_results", default=os.path.join(ROOT, "results_inference"))
    parser.add_argument("--csv", default=os.path.join(ROOT, "results", "runs.csv"),
                        help="runs.csv of experiments/collect.py, for runs without a results_inference folder")
    parser.add_argument("--keep", type=int, nargs="*", default=[], help="epochs to keep in every run")
    parser.add_argument("--active", nargs="*", default=None,
                        help="run names to leave alone (default: names in squeue; 'none' for no run)")
    parser.add_argument("--min_suites", type=int, default=1,
                        help="evaluations needed before a checkpoint may go (default 1: the ckpt jobs run MVSEC dt1)")
    parser.add_argument("--delete", action="store_true", help="delete (default: dry run)")
    args = parser.parse_args()

    if args.active is None:
        active = queued_names()
    else:
        active = set() if args.active == ["none"] else set(args.active)
    print("left alone (in the queue): " + (" ".join(sorted(active)) or "none") + "\n")

    in_csv = csv_checkpoints(args.csv)
    total, kept_unevaluated = 0, 0
    for run in sorted(list_runs(args.path_mlflow), key=lambda r: r["name"]):
        files = sorted(glob.glob(os.path.join(run["dir"], "artifacts", "checkpoints", "epoch_*.pth")))
        if not files:
            continue
        label = run["name"] or run["run_id"]
        if run["name"] in active:
            print("skip {:<55} in the queue ({} checkpoints)".format(label, len(files)))
            continue
        delete, missing = [], []
        for path in files:
            name = os.path.basename(path)[:-4]
            if int(name.split("_")[1]) in args.keep:
                continue
            if (evaluated(args.path_results, run["run_id"], name, path) < args.min_suites
                    and (run["run_id"], name) not in in_csv):
                missing.append(name)
                continue
            delete.append(path)
        size = sum(os.path.getsize(p) for p in delete)
        total += size
        kept_unevaluated += len(missing)
        print("{} {:<55} {:3d} files {:6.2f} GB{}".format(
            "del " if args.delete else "would", label, len(delete), size / 1e9,
            "  (kept, not evaluated: {})".format(" ".join(missing)) if missing else ""))
        if args.delete:
            for path in delete:
                os.remove(path)

    print("\n{} {:.1f} GB (file sizes; du on /home shows about twice this)".format(
        "Freed" if args.delete else "Would free", total / 1e9))
    if kept_unevaluated:
        print("{} checkpoints kept because their evaluation is missing".format(kept_unevaluated))
    if not args.delete:
        print("Dry run: add --delete to remove them")


if __name__ == "__main__":
    main()
