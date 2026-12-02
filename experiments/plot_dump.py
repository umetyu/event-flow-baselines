"""
Figures of the frames stored with EVFLOW_DUMP (cluster/submit_dump.sh): one figure per frame, one row per
run: two input channels, predicted flow, ground-truth flow (both in pixels over the ground-truth interval,
shown only where the AEE is computed), and the error.

    python experiments/plot_dump.py --dump results_dump/frames --out results_dump/figures
"""

import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import hsv_to_rgb


def flow_rgb(flow, mask, vmax):
    """Direction = hue, magnitude = brightness (white where the AEE is not computed)."""
    u, v = flow
    mag = np.sqrt(u ** 2 + v ** 2)
    hue = (np.arctan2(v, u) + np.pi) / (2 * np.pi)
    hsv = np.stack([hue, np.ones_like(hue), np.clip(mag / vmax, 0, 1)], -1)
    rgb = hsv_to_rgb(hsv)
    rgb[~mask] = 1.0
    return rgb


def wheel(n=64):
    y, x = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]
    r = np.sqrt(x ** 2 + y ** 2)
    rgb = flow_rgb(np.stack([x, y]), r <= 1, 1.0)
    return rgb


def input_channels(inp, encoding):
    """Two channels to show and their labels."""
    if encoding == "voxel":
        return [(inp[0], "voxel bin 0 (oldest)"), (inp[-1], "voxel bin {} (newest)".format(len(inp) - 1))]
    if encoding == "cnt":
        return [(inp[0], "count +"), (inp[1], "count -")]
    return [(inp[0], "time surface +"), (inp[len(inp) // 2], "time surface -")]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump", default="results_dump/frames")
    parser.add_argument("--out", default="results_dump/figures")
    parser.add_argument("--runs", nargs="*", help="order of the rows (default: all)")
    args = parser.parse_args()
    runs = args.runs or sorted(os.listdir(args.dump))
    frames = sorted({os.path.basename(f) for r in runs for f in glob.glob(os.path.join(args.dump, r, "frame_*.npz"))})
    os.makedirs(args.out, exist_ok=True)
    print("{:46s} {:>7s} {:>7s} {:>7s} {:>7s}".format("run (mean over frames)", "AEE", "|pred|", "|gt|", "cos"))
    stats = {r: [] for r in runs}
    for frame in frames:
        fig, axes = plt.subplots(len(runs), 5, figsize=(17, 3.4 * len(runs)), squeeze=False)
        for row, run in enumerate(runs):
            path = os.path.join(args.dump, run, frame)
            if not os.path.exists(path):
                continue
            d = np.load(path)
            mask = d["mask"] > 0
            pred, gt = d["pred"], d["gt"]
            pm, gm = np.sqrt((pred ** 2).sum(0)), np.sqrt((gt ** 2).sum(0))
            cos = ((pred * gt).sum(0) / (pm * gm + 1e-9))[mask].mean()
            stats[run].append((float(d["aee"]), pm[mask].mean(), gm[mask].mean(), cos))
            vmax = max(np.percentile(gm[mask], 95), 1e-3) if mask.any() else 1.0
            for col, (img, label) in enumerate(input_channels(d["inp"], str(d["encoding"]))):
                ax = axes[row, col]
                lim = np.abs(img).max() or 1.0
                ax.imshow(img, cmap="gray" if img.min() >= 0 else "RdBu_r", vmin=-lim if img.min() < 0 else 0, vmax=lim)
                ax.set_title(label, fontsize=9)
            axes[row, 2].imshow(flow_rgb(pred, mask, vmax))
            axes[row, 2].set_title("predicted |flow| {:.2f} px, cos {:.2f}".format(pm[mask].mean(), cos), fontsize=9)
            axes[row, 3].imshow(flow_rgb(gt, mask, vmax))
            axes[row, 3].set_title("ground truth |flow| {:.2f} px".format(gm[mask].mean()), fontsize=9)
            err = np.sqrt(((pred - gt) ** 2).sum(0))
            err[~mask] = np.nan
            im = axes[row, 4].imshow(err, cmap="magma", vmin=0, vmax=3 * vmax)
            axes[row, 4].set_title("endpoint error, AEE {:.2f}".format(float(d["aee"])), fontsize=9)
            fig.colorbar(im, ax=axes[row, 4], fraction=0.046)
            axes[row, 0].set_ylabel(run.replace("_w1000_seed0", ""), fontsize=9)
            for ax in axes[row]:
                ax.set_xticks([])
                ax.set_yticks([])
        inset = fig.add_axes([0.005, 0.005, 0.05, 0.05])
        inset.imshow(wheel())
        inset.axis("off")
        fig.suptitle("{} - colour: direction (wheel bottom left), brightness: magnitude (same scale per row)".format(
            frame[:-4]), fontsize=11)
        fig.tight_layout(rect=[0, 0.02, 1, 0.97])
        fig.savefig(os.path.join(args.out, frame.replace(".npz", ".png")), dpi=80)
        plt.close(fig)
    for run in runs:
        if stats[run]:
            a = np.array(stats[run])
            print("{:46s} {:7.3f} {:7.3f} {:7.3f} {:7.3f}".format(run[:46], *a.mean(0)))
    print("Written: {} figures in {}".format(len(frames), args.out))


if __name__ == "__main__":
    main()
