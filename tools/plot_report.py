"""
Report figures from report_data/ (no cluster access needed):

    fig_ckpt_aee.png   MVSEC dt1 AEE of the per-epoch checkpoints (mean of the four test sequences)
    fig_loss.png       training loss and outdoor_day2 validation loss per epoch

    python tools/plot_report.py [--extra_csv older_runs.csv ...] [--out figures]
--extra_csv adds checkpoint rows missing from report_data/runs.csv (e.g. a runs.csv from git history).
"""

import argparse
import collections
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# colour follows the input (categorical slots of the reference palette, fixed order)
SERIES = {
    "voxel": ("voxel (5 bins)", "#257de0", "-"),
    "cnt": ("count", "#f47230", "-"),
    "tsn": ("TS no decay", "#00b894", "-"),
    "tsw20": ("TS τ = 20 ms, displacement", "#f2a600", "-"),
    "tsw20-vel": ("TS τ = 20 ms, velocity", "#6a4ce2", "-"),
    "tsw80": ("TS τ = 80 ms", "#ee7fac", "-"),
}
PANELS = [
    ("EV-FlowNet", {"voxel": "s5b_evflownet-voxel5", "cnt": "s5b_evflownet-cnt", "tsn": "s6_evflownet-tsn",
                    "tsw20": "s6_evflownet-tsw20", "tsw20-vel": "s6_evflownet-tsw20-vel"}),
    ("ConvGRU (lr 5e-5)", {k: "s6_gru-evflownet-{}-lr5e-05".format(v) for k, v in
                                      [("voxel", "voxel5"), ("cnt", "cnt"), ("tsn", "tsn"),
                                       ("tsw20", "tsw20"), ("tsw80", "tsw80")]}),
]
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def ckpt_aee(paths):
    """{run: {epoch: mean AEE over sequences}} for MVSEC_dt1 checkpoint rows; earlier files fill gaps only."""
    per = collections.defaultdict(dict)
    for path in paths:
        values = collections.defaultdict(list)
        with open(path, newline="") as fid:
            for row in csv.DictReader(fid):
                if row["metric"] == "AEE" and row["suite"].startswith("MVSEC_dt1_ckpt-epoch_"):
                    epoch = int(row["suite"].rsplit("_", 1)[1])
                    values[(row["run"], epoch)].append(float(row["value"]))
        for (run, epoch), v in values.items():
            if len(v) == 4:
                per[run].setdefault(epoch, sum(v) / len(v))
    return per


def losses(run):
    path = os.path.join(ROOT, "report_data", "metrics", run + ".csv")
    out = {"loss": [], "val_loss_od2": []}
    with open(path, newline="") as fid:
        for row in csv.DictReader(fid):
            for key in out:
                if row.get(key):
                    out[key].append((int(row["epoch"]), float(row[key])))
    return out


def style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.tick_params(colors=MUTED, labelsize=8)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color("#bbbbbb")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra_csv", nargs="*", default=[])
    parser.add_argument("--out", default=os.path.join(ROOT, "figures"))
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    runs_csv = os.path.join(ROOT, "report_data", "runs.csv")
    per = ckpt_aee([runs_csv] + args.extra_csv)
    plt.rcParams.update({"font.family": "DejaVu Sans"})

    # per-epoch AEE
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (title, runs) in zip(axes, PANELS):
        for key, prefix in runs.items():
            label, color, ls = SERIES[key]
            run = prefix + "_w1000_seed0"
            pts = sorted(per.get(run, {}).items())
            if not pts:
                continue
            x = [e + 1 for e, _ in pts]
            ax.plot(x, [v for _, v in pts], ls, color=color, lw=2, marker="o", ms=4, label=label)
        ax.axhline(1.602, color=MUTED, lw=1, ls=":")
        ax.text(1, 1.602, " zero flow", fontsize=8, color=MUTED, va="bottom")
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20, 50, 100, 200])
        ax.set_xticklabels(["0", "1", "4", "9", "19", "49", "99", "199"])
        ax.set_xlabel("epoch (log scale)", fontsize=9, color=MUTED)
        style(ax, title, "AEE, MVSEC dt=1 (px)")
        ax.legend(fontsize=8, frameon=False, loc="upper right")
    axes[0].set_ylim(0.6, 2.2)
    fig.text(0.01, 0.01, "Mean of indoor_flying1–3 and outdoor_day1, checkpoints saved at the end of the epoch. "
             "The tables use the weights with the lowest training loss instead. One seed.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(args.out, "fig_ckpt_aee.png"), dpi=200)

    # losses
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex="col")
    for r, (title, runs) in enumerate(PANELS):
        for key, prefix in runs.items():
            label, color, ls = SERIES[key]
            data = losses(prefix + "_w1000_seed0")
            for c, metric in enumerate(["loss", "val_loss_od2"]):
                pts = data[metric]
                if not pts:
                    continue
                x, y = [e for e, _ in pts], [v for _, v in pts]
                if metric == "val_loss_od2":  # noisy: raw values faint, 9-epoch centred mean on top
                    axes[r, c].plot(x, y, ls, color=color, lw=0.8, alpha=0.25)
                    k = 4
                    y = [sum(y[max(0, i - k):i + k + 1]) / len(y[max(0, i - k):i + k + 1]) for i in range(len(y))]
                axes[r, c].plot(x, y, ls, color=color, lw=1.8, label=label)
        style(axes[r, 0], title + ": training loss (UZH-FPV)", "CMax loss")
        style(axes[r, 1], title + ": validation loss (outdoor_day2)", "CMax loss")
        axes[r, 0].legend(fontsize=8, frameon=False)
    for c in range(2):
        axes[1, c].set_xlabel("epoch", fontsize=9, color=MUTED)
    fig.text(0.01, 0.005, "Same CMax loss in both columns. Validation: faint line per epoch, bold line 9-epoch mean. One seed.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(os.path.join(args.out, "fig_loss.png"), dpi=200)
    print("written to " + args.out)


if __name__ == "__main__":
    main()
