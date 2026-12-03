"""
Copies the numbers needed for figures and the report into report_data/ (text only, tracked by git):

    report_data/runs.csv, summary.md    tables of experiments/collect.py (results/)
    report_data/metrics/<run>.csv       per epoch: training loss, validation losses, epoch time

    python tools/export_report_data.py
Weights are not exported.
"""

import argparse
import csv
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from common import list_runs, read_metric  # noqa: E402

KEYS = ["loss", "val_loss_od2", "val_loss", "epoch_time_s"]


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

    index = []
    for run in sorted(list_runs(args.path_mlflow), key=lambda r: r["name"]):
        series = {key: dict(read_metric(run["dir"], key)) for key in KEYS}
        steps = sorted(set().union(*[s.keys() for s in series.values()]))
        if not steps or not run["name"]:
            continue
        with open(os.path.join(args.out, "metrics", run["name"] + ".csv"), "w", newline="") as fid:
            writer = csv.writer(fid)
            writer.writerow(["epoch"] + KEYS)
            for step in steps:
                writer.writerow([step] + [series[key].get(step, "") for key in KEYS])
        index.append([run["name"], run["run_id"], run["experiment"], len(series["loss"])])

    with open(os.path.join(args.out, "metrics", "index.csv"), "w", newline="") as fid:
        writer = csv.writer(fid)
        writer.writerow(["run", "run_id", "experiment", "epochs"])
        writer.writerows(index)
    print("{} runs written to {}".format(len(index), args.out))


if __name__ == "__main__":
    main()
