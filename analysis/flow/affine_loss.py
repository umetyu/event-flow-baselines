"""S23 training loss, shown at two scales. No validation or test data."""
import csv
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[2] / "report_data"
out = root / "kuma" / "checks"
names = [
    ("s23_02", "CNN + Hebbian  /  Affine", "#b44a1f"),
    ("s23_03", "Miconi  /  Affine", "#3655ae"),
    ("s23_05", "Multi-τ  /  Affine", "#008275"),
    ("s23_01", "CNN + Hebbian  /  Affine + Depth", "#76539c"),
]
fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.3), gridspec_kw={"width_ratios": [1.35, 1]})
fig.subplots_adjust(left=.082, bottom=.25, right=.976, top=.84, wspace=.28)
for ax, title in [(a, "A   Full training history"), (b, "B   First 20 epochs, expanded scale")]:
    ax.set_title(title, loc="left", pad=13, fontsize=12, weight="bold")
    ax.set_xlabel("Epoch")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#b7bfc9")
    ax.tick_params(length=0, pad=6, colors="#3e4c5a", labelsize=9)
    ax.grid(axis="y", color="#e4e8ed", lw=.8)
    ax.set_axisbelow(True)
a.set_ylabel("Training loss")
a.set_xticks([1, 50, 100, 150, 200])
a.set_xlim(1, 200)
a.set_ylim(.68, .835)
b.set_xticks([1, 5, 10, 12, 15, 20])
b.set_xlim(.7, 20.3)
b.set_ylim(.807, .83)
b.axvline(12, color="#7b8492", ls="--", lw=1)
for i, (key, label, color) in enumerate(names):
    path, = (root / "kuma" / "metrics").glob(key + "_*seed0.csv")
    with path.open() as f:
        rows = list(csv.DictReader(f))
    assert [int(r["epoch"]) for r in rows] == list(range(200))
    loss = [float(r["loss"]) for r in rows]
    a.plot(range(1, 201), loss, lw=.8, color=color, alpha=.45)
    a.plot(range(5, 201), [mean(loss[j-5:j]) for j in range(5, 201)], color=color, lw=1.8, label=label)
    if i < 2:
        assert loss.index(min(loss)) + 1 == 12
        b.plot(range(1, 21), loss[:20], color=color, lw=1.5, marker="o", ms=3)
        b.scatter(12, loss[11], s=54, ec="white", color=color, zorder=4)
        b.text(12 + (1 if i == 0 else -1), .8093, f"{loss[11]:.4f}",
               color=color, ha="left" if i == 0 else "right", size=10, weight="bold")
fig.legend(handles=a.lines[1::2], ncol=2, loc="lower center", frameon=False, fontsize=9)
fig.savefig(out / "s23_affine_loss.png", dpi=165)
