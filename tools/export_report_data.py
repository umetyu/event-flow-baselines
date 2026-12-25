"""
Copies the numbers needed for figures and the report into report_data/ (text only, tracked by git):

    report_data/runs.csv, summary.md    tables of experiments/collect.py (results/)
    report_data/metrics/<run>.csv       per epoch: training loss, validation losses, epoch time, dt1 AEE

    python tools/export_report_data.py
Weights are not exported.
"""

import argparse
import csv
import os
import statistics
import shutil
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from common import list_runs, read_metric  # noqa: E402

KEYS = ["loss", "val_loss_od2", "val_loss", "epoch_time_s", "aee_od2_dt1", "aee_mvsec_dt1"]


def export_metrics(run_dir, name, directory):
    """Snapshot all logged epochs, including any before a resume, without exposing partial CSVs."""
    if not name or name != os.path.basename(name):
        return None
    keys = KEYS.copy()
    if os.path.isfile(os.path.join(run_dir, "metrics", "depth_tv")):
        keys.extend(["loss_without_tv", "depth_tv", "weighted_depth_tv"])
    series = {key: dict(read_metric(run_dir, key)) for key in keys}
    steps = sorted(set().union(*series.values()))
    if not steps:
        return None
    os.makedirs(directory, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=directory, newline="", delete=False) as fid:
        try:
            writer = csv.writer(fid, lineterminator="\n")
            writer.writerow(["epoch"] + keys)
            for step in steps:
                writer.writerow([step] + [series[key].get(step, "") for key in keys])
            fid.flush()
        except BaseException:
            os.unlink(fid.name)
            raise
    os.replace(fid.name, os.path.join(directory, name + ".csv"))
    return len(series["loss"])


def export_checkpoint_aee(directory):
    """Join measured dt1 checkpoint scores on run and zero-based epoch. Ignore final/best rows."""
    table = {}
    with open(os.path.join(directory, "runs.csv"), newline="") as fid:
        for row in csv.DictReader(fid):
            suite, sep, step = row["suite"].partition("_ckpt-epoch_")
            if not sep or not step.isdigit() or row["metric"] != "AEE" or suite not in ("OD2_dt1", "MVSEC_dt1"):
                continue
            key = (row["run"], int(step))
            table.setdefault(key, {}).setdefault(suite, {})[row["sequence"]] = float(row["value"])
    with open(os.path.join(directory, "checkpoint_aee.csv"), "w", newline="") as fid:
        writer = csv.writer(fid, lineterminator="\n")
        writer.writerow(["run", "epoch", "aee_od2_dt1", "aee_mvsec_dt1"])
        for (name, epoch), suites in sorted(table.items()):
            od2 = suites.get("OD2_dt1", {})
            mvsec = suites.get("MVSEC_dt1", {})
            writer.writerow([name, epoch, statistics.mean(od2.values()) if len(od2) == 1 else "",
                             statistics.mean(mvsec.values()) if len(mvsec) == 4 else ""])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--path_mlflow", default=os.path.join(ROOT, "mlruns"))
    parser.add_argument("--results", default=os.path.join(ROOT, "results"))
    parser.add_argument("--out", default=os.path.join(ROOT, "report_data"))
    args = parser.parse_args()

    os.makedirs(os.path.join(args.out, "metrics"), exist_ok=True)
    for name in ["runs.csv", "summary.md"]:
        src = os.path.join(args.results, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(args.out, name))
        else:
            print("missing " + src)

    if os.path.isfile(os.path.join(args.out, "runs.csv")):
        export_checkpoint_aee(args.out)

    index = []
    for run in sorted(list_runs(args.path_mlflow), key=lambda r: r["name"]):
        count = export_metrics(run["dir"], run["name"], os.path.join(args.out, "metrics"))
        if count is not None:
            index.append([run["name"], run["run_id"], run["experiment"], count])

    with open(os.path.join(args.out, "metrics", "index.csv"), "w", newline="") as fid:
        writer = csv.writer(fid)
        writer.writerow(["run", "run_id", "experiment", "epochs"])
        writer.writerows(index)
    print("{} runs written to {}".format(len(index), args.out))


if __name__ == "__main__":
    main()
