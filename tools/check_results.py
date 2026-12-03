"""
What each run still has for figures and the report: epochs of training loss and validation loss in
MLflow, the weights of the lowest training loss, the epoch checkpoints left, and its rows in runs.csv.

    python tools/check_results.py [--match s6_]
"""

import argparse
import csv
import glob
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from common import list_runs, read_metric  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path_mlflow", default=os.path.join(ROOT, "mlruns"))
    parser.add_argument("--csv", default=os.path.join(ROOT, "results", "runs.csv"))
    parser.add_argument("--match", default="", help="only runs whose name contains this text")
    args = parser.parse_args()

    rows, ckpt_rows = {}, {}
    if os.path.isfile(args.csv):
        with open(args.csv, newline="") as fid:
            for row in csv.DictReader(fid):
                if row["metric"] != "AEE":
                    continue
                if "_ckpt-epoch_" in row["suite"]:
                    ckpt_rows.setdefault(row["run_id"], set()).add(row["suite"].split("_ckpt-")[1])
                elif row["suite"] in ("MVSEC_dt1", "MVSEC_dt4"):
                    rows.setdefault(row["run_id"], set()).add(row["suite"][-3:])

    print("{:<48} {:>5} {:>7} {:>6} {:>6} {:>8} {:>9}".format(
        "run", "loss", "val_od2", "model", "epochs", "AEE", "ckpt AEE"))
    for run in sorted(list_runs(args.path_mlflow), key=lambda r: r["name"]):
        if args.match not in run["name"]:
            continue
        loss = read_metric(run["dir"], "loss")
        val = read_metric(run["dir"], "val_loss_od2")
        model = os.path.isfile(os.path.join(run["dir"], "artifacts", "model", "data", "model.pth"))
        epochs = len(glob.glob(os.path.join(run["dir"], "artifacts", "checkpoints", "epoch_*.pth")))
        print("{:<48} {:>5} {:>7} {:>6} {:>6} {:>8} {:>9}".format(
            run["name"][:48], len(loss), len(val), "yes" if model else "NO", epochs,
            "+".join(sorted(rows.get(run["run_id"], []))) or "-", len(ckpt_rows.get(run["run_id"], []))))


if __name__ == "__main__":
    main()
