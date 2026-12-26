"""Validate common frames, then draw a 200-epoch comparison from numeric results only."""
import csv
from math import isclose
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parents[3] / "report_data"
out = root/"depth/s13"


def rows(path):
    with path.open(encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


jobs = {11: 5402517, 12: 5402616, 13: 5402873}
models = {"Fixed 80 ms GN0": "06", "Miconi GN0": "10"}
scores = {r["run"][:6]: float(r["epoch200_mvsec_dt1"]) for r in rows(root/"kuma/scores.csv")
          if r["run"].startswith(("s11_", "s12_", "s13_"))}
reference = None
table = {}
for stage, job in jobs.items():
    folder = root/f"depth/s{stage}/check-{job}"
    data = rows(folder/"DepthGN-GT-frames.csv")
    assert len(data) == 40 and all(r["epoch"] == "200" for r in data)
    keys = {tuple(r[k] for k in ("frame","time_s","gt_index","gt_minus_aps_ms",
                                 "region","n_px","model","uniform_mae")) for r in data}
    assert len(keys) == 40 and (reference is None or keys == reference)
    reference = keys
    for stats in rows(folder/"DepthGN-GT-summary.csv"):
        model, region = stats["model"], stats["region"]
        samples = [s for s in data if s["model"] == model and s["region"] == region]
        assert len({s["frame"] for s in samples}) == len(samples) == 10
        assert stats["epoch"] == "200" and stats["frames"] == "10"
        for source, target in (("spearman", "mean_spearman"),
                               ("relative_inverse_depth_mae", "mean_mae"), ("uniform_mae", "mean_uniform_mae")):
            assert isclose(mean(float(r[source]) for r in samples), float(stats[target]), abs_tol=1e-9)
        aee = scores[f"s{stage}_{models[model]}"]
        table[region, model, stage] = dict(stage=f"S{stage}", mvsec_dt1_px=aee, **stats)
assert len(table) == 12
with (out/"gt-comparison.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=next(iter(table.values())).keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(table[k] for k in sorted(table))

svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="620" viewBox="0 0 1080 620">',
       '<rect width="1080" height="620" fill="white"/>',
       '<g font-family="Arial, sans-serif" fill="#17314a">']


def label(x, y, text, size=15, color="#17314a", anchor="start"):
    svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" text-anchor="{anchor}">{text}</text>')


label(25, 38, "Relative inverse depth at epoch 200", 26)
label(25, 66, "Indoor Flying 1   /   Mean over 10 matched frames   /   Dashed line marks the uniform prediction")
for j, (region, name) in enumerate((("valid","All valid pixels"), ("event","Valid pixels with events"))):
    offset = j*530
    label(offset+25, 116, name, 21)
    label(offset+195, 155, "MAE  ↓", 16)
    label(offset+420, 155, "Spearman  ↑", 16)
    x = lambda v: offset + 153 + (v-.30)*1450
    baseline = float(table[region, "Miconi GN0", 11]["mean_uniform_mae"])
    for tick in (.30,.35,.40,.45):
        svg.append(f'<path d="M{x(tick)},175v335" stroke="#dfe6eb"/>')
        label(x(tick), 537, f"{tick:.2f}", 14, anchor="middle")
    svg.append(f'<path d="M{x(baseline)},175v335" stroke="#405a70" stroke-dasharray="5 5"/>')
    label(offset+25, 585, f"Uniform MAE   {baseline:.4f}", 16)
    for m, model in enumerate(models):
        label(offset+25, 194+166*m, model.removesuffix(" GN0"), 17)
        for i, stage in enumerate(jobs):
            y = 228+166*m+42*i
            row = table[region,model,stage]
            val, corr = float(row["mean_mae"]), float(row["mean_spearman"])
            color = ("#275399", "#047e73", "#b14321")[i]
            label(offset+43, y+5, f"S{stage}", 16, color)
            svg.append(f'<path d="M{x(baseline)},{y}H{x(val)}" stroke="{color}" stroke-width="2"/>')
            svg.append(f'<circle cx="{x(val)}" cy="{y}" r="5" fill="{color}"/>')
            label(x(val)+10, y+5, f"{val:.4f}", 15, color)
            label(offset+465, y+5, f"{corr:.3f}", 16, color, "middle")
(out/"gt-comparison.svg").write_text("\n".join(svg+["</g></svg>", ""]))
