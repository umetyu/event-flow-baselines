"""Plot measured S14–S22 checkpoints. Run with Python 3 from any directory."""
from pathlib import Path
import csv
from statistics import mean
from math import isfinite
from html import escape

root = Path(__file__).resolve().parents[2] / "report_data"
source = root / "kuma/metrics"
out = root / "paired"
out.mkdir(exist_ok=True)
epochs = (20, 50, 100, 150, 200)
dense = [("s10_07", "Multi-τ"), ("s10_09", "Miconi"), ("s14_01", "Static"),
         ("s14_02", "Pixel"), ("s14_03", "Spatial"), ("s14_04", "Oja"),
         ("s16_01", "Lagged pairs"), ("s19_01", "Pixel Oja"),
         ("s20_01", "Diagonal"), ("s21_01", "Conv Oja"), ("s22_01", "Conv pairs")]
voxel = [("s10_13", "Original"), ("s15_01", "Separate"), ("s15_02", "Centered"),
         ("s15_03", "Smooth"), ("s17_01", "Tied"), ("s18_01", "Angular")]
ts = [("s10_04", "Original"), ("s15_04", "Separate"), ("s15_05", "Centered"),
      ("s15_06", "Smooth"), ("s17_02", "Tied"), ("s18_02", "Angular")]
groups = {"Dense flow": dense, "Affine + depth  /  Voxel": voxel,
          "Affine + depth  /  TS 20 ms": ts}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def metrics(key):
    files = list(source.glob(key + "_*seed0.csv"))
    if not files:
        return {}
    path, = files
    data = rows(path)
    by_epoch = {int(row["epoch"]) + 1: row for row in data}
    assert len(data) == len(by_epoch), key
    result = {}
    for e in epochs:
        window = [by_epoch.get(i, {}).get("aee_od2_dt1") for i in range(e-4, e+1)]
        if all(window):
            result[e, 0] = mean(map(float, window))
        test = by_epoch.get(e, {}).get("aee_mvsec_dt1")
        if test:
            result[e, 1] = float(test)
    return result


flow = {key: metrics(key) for group in groups.values() for key, _ in group}
depth = {}
for path in sorted(source.glob("gt-s1[578]-ep*-summary.csv")):
    frames = rows(path.with_name(path.name.replace("summary", "frames")))
    for row in rows(path):
        ep = int(row["epoch"])
        if row["region"] != "valid" or ep not in epochs:
            continue
        subset = [r for r in frames if r["model"] == row["model"] and r["region"] == "valid"]
        assert sorted(int(r["frame"]) for r in subset) == [450,700,950,977,1000,1030,1061,1300,1550,1800]
        assert all(int(r["epoch"]) == ep for r in subset)
        key = row["model"][:6]
        for j, field in enumerate(("mean_mae", "mean_spearman")):
            if row[field]:
                depth.setdefault(key, {})[ep, j] = float(row[field])
        uniform = float(row["mean_uniform_mae"])
        assert abs(depth.setdefault("flat", {}).setdefault((ep, 0), uniform) - uniform) < 1e-8

# Positive differences always mean higher measured AEE. No comparison across epochs.
with (out / "deltas.csv").open("w", newline="") as stream:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(["epoch", "candidate", "control", "od2_last5_delta_px", "mvsec_delta_px"])
    for group in groups.values():
        for key, _ in group:
            if key.startswith("s10"):
                continue
            if key.startswith("s16"):
                controls = ["s14_03"]
            elif key.startswith("s22"):
                controls = ["s21_01", "s14_03", "s14_04", "s10_07"]
            elif key.startswith("s21"):
                controls = ["s14_04", "s14_02"]
            elif key.startswith("s20"):
                controls = ["s14_02"]
            elif key.startswith("s19"):
                controls = ["s14_04", "s14_02"]
            elif key.startswith("s18"):
                controls = [group[4][0], group[2][0]]
            elif key.startswith("s17"):
                controls = [group[2][0]]
            elif group == dense:
                controls = ["s14_01", "s10_07", "s10_09"]
            else:
                controls = [x for x, _ in group[:3]]
            for base in controls:
                if key == base:
                    continue
                for ep in epochs:
                    delta = [f"{flow[key][ep,j]-flow[base][ep,j]:.6f}"
                             if (ep,j) in flow[key] and (ep,j) in flow[base] else "" for j in (0,1)]
                    if any(delta):
                        writer.writerow([ep, key, base, *delta])


def plot(name, title, labels, sections, values, foot):
    parts = []

    def text(x, y, label, size=15, color="#183047", bold=False, anchor="start"):
        parts.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                     f'fill="{color}" font-weight="{700 if bold else 400}">{escape(str(label))}</text>')

    text(24, 37, title, 25, bold=True)
    for j, label in enumerate(labels):
        text(298 + j*426, 78, label, 17, "#225778", True)
        for i, ep in enumerate(epochs):
            text(337 + j*426 + i*79, 104, ep, 14, "#546979", True, "middle")
    text(24, 104, "Training epochs", 14, "#546979", True)
    y = 124
    for heading, group in sections.items():
        text(24, y+21, heading, 17, bold=True)
        y += 33
        for key, label in group:
            text(24, y+21, key.upper() if key != "flat" else "", 13, "#546979")
            text(106, y+21, label, 15, bold=True)
            for j in (0, 1):
                for i, ep in enumerate(epochs):
                    x = 337 + j*426 + i*79
                    value = values.get(key, {}).get((ep, j))
                    pool = [values[k][ep,j] for k, _ in group if (ep,j) in values.get(k,{})]
                    bg = "#f4f6f8"
                    if value is not None:
                        assert isfinite(value)
                        # Darker cells indicate lower error or higher correlation within a column.
                        span = max(pool) - min(pool)
                        if span:
                            strength = (max(pool) - value) / span
                            if name == "depth" and j == 1:
                                strength = 1 - strength
                            bg = ["#eef5f7","#deedf2","#cce7eb","#b6e0e1","#94d4d1"][round(4*strength)]
                    parts.append(f'<rect x="{x-38}" y="{y}" width="76" height="29" rx="3" fill="{bg}"/>')
                    text(x, y+20, f"{value:.4f}" if value is not None else "–", 15,
                         "#153446" if value is not None else "#8795a0", anchor="middle")
            y += 32
        y += 10
    text(24, y+21, foot, 14)
    text(24, y+44, "Darker shading marks better values within each group and epoch. Dashes indicate unavailable values. Seed 0 only.", 14)
    height = y + 66
    doc = [f'<svg xmlns="http://www.w3.org/2000/svg" width="1150" height="{height}" viewBox="0 0 1150 {height}">',
           '<rect width="100%" height="100%" fill="white"/>', '<g font-family="Arial, Helvetica, sans-serif">',
           *parts, '</g></svg>']
    (out / (name + ".svg")).write_text("\n".join(doc) + "\n", encoding="utf-8")


plot("flow", "Optical flow at matched checkpoints", ["OD2 validation · last 5 epochs", "MVSEC test · 4 sequences"],
     groups, flow, "Average endpoint error in pixels at dt1. Lower is better. Validation uses the trailing mean. Test values use the exact checkpoint.")
plot("depth", "Relative inverse depth on Indoor Flying 1", ["Mean absolute error ↓", "Spearman correlation ↑"],
     {heading: [("flat", "Uniform")] + group[1:] for heading, group in groups.items() if group != dense},
     depth, "Means over the same 10 frames and valid pixels. Uniform prediction has no rank correlation. Depth ground truth is for reporting only.")
