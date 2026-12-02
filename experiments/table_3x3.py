"""
The 3 x 3 table of step 6 (rows: optimization, EV-FlowNet, ConvGRU EV-FlowNet; columns: inputs), AEE on
MVSEC averaged over the four sequences, from results/runs.csv:

    python experiments/table_3x3.py                 # weights of the lowest training loss
    python experiments/table_3x3.py --weights od2   # weights of the lowest outdoor_day2 validation loss
"""

import argparse
import csv
from collections import defaultdict

INPUTS = [("voxel5", "voxel (5 bins)"), ("cnt", "count"), ("tsn", "TS no decay"),
          ("tsw5", "TS tau 5 ms"), ("tsw20", "TS tau 20 ms"), ("tsw80", "TS tau 80 ms"),
          ("tsv20", "TS 20ms win"), ("tsw5-vel", "vel tau 5"), ("tsw20-vel", "vel tau 20"), ("tsw80-vel", "vel tau 80")]
ROWS = [
    ("EV-FlowNet (lr 2e-4)", {"voxel5": "s5b_evflownet-voxel5_w1000_seed0", "cnt": "s5b_evflownet-cnt_w1000_seed0",
                               **{k: "s6_evflownet-{}_w1000_seed0".format(k) for k in ["tsn", "tsw5", "tsw20", "tsw80", "tsv20", "tsw5-vel", "tsw20-vel", "tsw80-vel"]}}),
    ("ConvGRU (lr 5e-5)", {k: "s6_gru-evflownet-{}-lr5e-05_w1000_seed0".format(k) for k, _ in INPUTS}),
    ("ConvGRU (lr 2e-4)", {"voxel5": "s6_gru-evflownet-voxel5_w1000_seed0", "cnt": "EVFlowNet",
                           "tsw20": "s6_gru-evflownet-tsw20_w1000_seed0"}),
]
OPT = [("zero flow", "opt-zero_n30000"), ("Gallego 2018 (32 px)", "opt-gallego_n30000"),
       ("dense CMax, variance", "opt-cmax-variance_n30000"), ("Shiba 2022", "opt-shiba_n30000")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="results/runs.csv")
    parser.add_argument("--weights", choices=["train", "val", "od2"], default="train")
    args = parser.parse_args()
    suffix = {"train": "", "val": "_ckpt-val_best", "od2": "_ckpt-val_od2_best"}[args.weights]
    aee = defaultdict(list)
    for r in csv.DictReader(open(args.csv)):
        if r["metric"] == "AEE":
            aee[(r["run"], r["suite"])].append(float(r["value"]))
    mean = {k: sum(v) / len(v) for k, v in aee.items() if len(v) == 4}

    def cell(run, dt):
        v = mean.get((run, "MVSEC_dt{}{}".format(dt, suffix))) if run else None
        return "{:.3f}".format(v) if v is not None else "-"

    print("AEE on MVSEC (mean of indoor_flying1-3 and outdoor_day1), weights: {}".format(args.weights))
    for dt in (1, 4):
        print("\ndt={}".format(dt))
        print("{:22s}".format("") + "".join("{:>16s}".format(label) for _, label in INPUTS))
        for label, runs in ROWS:
            print("{:22s}".format(label) + "".join("{:>16s}".format(cell(runs.get(k), dt)) for k, _ in INPUTS))
    print("\noptimization (every 50th ground-truth map, dt=1, no input representation)")
    for label, run in OPT:
        v = mean.get((run, "MVSEC_dt1_stride50"))
        print("  {:22s} {}".format(label, "{:.3f}".format(v) if v is not None else "-"))


if __name__ == "__main__":
    main()
