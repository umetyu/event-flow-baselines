"""
Magnitude / direction diagnostics of the predicted flow on MVSEC (cluster/submit_diag.sh), from the
runs.csv of the diagnostic evaluation:

    python experiments/diagnose.py --csv results_diag/runs.csv

Per run and sequence (pixels with events and valid ground truth, as the AEE):
  AEE         average endpoint error
  |pred|      mean magnitude of the prediction, |gt| of the ground truth (= AEE of a zero flow)
  scale       scale that fits the prediction best to the ground truth over the sequence (<1: too large)
  cos, AE     mean cosine / angle between prediction and ground truth (1 / 0 deg: right direction)
  AEE@scale   AEE after the best scale of each frame (what a pure magnitude error would leave)
"""

import argparse
import csv
from collections import defaultdict

COLUMNS = [("AEE", "AEE"), ("diag_pred_mag", "|pred|"), ("diag_gt_mag", "|gt|"), ("diag_scale", "scale"),
           ("diag_cos", "cos"), ("diag_ae_deg", "AE deg"), ("diag_aee_scaled", "AEE@scale")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="results_diag/runs.csv")
    args = parser.parse_args()
    table = defaultdict(dict)
    for r in csv.DictReader(open(args.csv)):
        if r["metric"] in dict(COLUMNS):
            table[(r["run"], r["suite"], r["sequence"])][r["metric"]] = float(r["value"])
    header = "{:44s} {:22s}".format("run", "sequence") + "".join("{:>10s}".format(label) for _, label in COLUMNS)
    print(header)
    last = None
    for (run, suite, seq), vals in sorted(table.items()):
        if last is not None and run != last:
            print()
        last = run
        print("{:44s} {:22s}".format(run[:44], seq.replace("_data", "")[:22])
              + "".join("{:10.3f}".format(vals[m]) if m in vals else "{:>10s}".format("-") for m, _ in COLUMNS))


if __name__ == "__main__":
    main()
