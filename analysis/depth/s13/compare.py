"""Use matched MVSEC checkpoints, without interpolating missing epochs."""
import csv
from pathlib import Path

root = Path(__file__).resolve().parents[3] / "report_data"
out = root / "depth/s13"
out.mkdir(exist_ok=True)
steps = (11, 12, 13)
colors = ("#275399", "#047e73", "#b14321")
svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 445" width="960" height="445">',
       '<rect width="960" height="445" fill="white"/>',
       '<g font-family="Arial, sans-serif" font-size="15" fill="#17283d">']


def label(x, y, text, anchor="start", size=15, color="#17283d"):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" fill="{color}">{text}</text>')


label(30, 35, "MVSEC dt1   /   Mean AEE (px)   ↓", size=23)
label(30, 62, "Four sequences, equal weight. Each panel ends at the latest checkpoint shared by all three models.")
for i, method in enumerate(("S11   Tied motion", "S12   Separate translation", "S13   Separate + depth TV")):
    label(30 + 310*i, 96, method, size=17, color=colors[i])
with (out/"matched.csv").open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(["input", "epoch", "stage", "mvsec_dt1_px", "training_rho_std", "flat_fraction", "grad_l2"])
    for panel, (number, title) in enumerate((("06", "Fixed 80 ms"), ("10", "Miconi"))):
        aee, stats = {}, {}
        for step in steps:
            path, = (root/"kuma/metrics").glob(f"s{step}_{number}_*seed0.csv")
            with path.open() as stream:
                aee[step] = {int(r["epoch"])+1: float(r["aee_mvsec_dt1"])
                             for r in csv.DictReader(stream) if r["aee_mvsec_dt1"]}
            with path.with_suffix(".depth.csv").open() as stream:
                stats[step] = {int(r["epoch"]): r for r in csv.DictReader(stream) if r["size"] == "128"}
        epochs = sorted(set.intersection(*(set(v) for v in aee.values())))
        end = epochs[-1]
        left = 74 + panel*465
        label(left, 143, f"{title}   ·   epoch {end}", size=19)
        x = lambda e: left + 2*(e-50)
        y = lambda v: 360 - 250*(v-.8)
        for tick in (.8, 1, 1.2, 1.4, 1.6):
            label(left-12, y(tick)+5, f"{tick:.1f}", "end", 13)
            svg.append(f'<path d="M{left},{y(tick)}h300" stroke="#d8e0eb"/>')
        for e in (50,100,150,200):
            label(x(e), 383, e, "middle", 14)
        label(left+150, 415, "Epoch", "middle")
        ordered = sorted(steps, key=lambda s: aee[s][end], reverse=True)
        for i, step in enumerate(steps):
            for e in epochs:
                r = stats[step][e]
                writer.writerow([title, e, step, aee[step][e], r["rho_spatial_std"],
                                 r["fraction_sd_lt_1e-6"], r["head_grad_l2_preclip"]])
            pts = [(x(e), y(aee[step][e])) for e in epochs if e >= 50]
            points = ' '.join(f'{u},{v:.2f}' for u, v in pts)
            svg.append(f'<polyline points="{points}" fill="none" stroke="{colors[i]}" stroke-width="2.6"/>')
            for u, v in pts:
                svg.append(f'<circle cx="{u}" cy="{v:.2f}" r="4" fill="{colors[i]}"/>')
            pos = y(sum(aee[s][end] for s in steps)/3) + 21*(ordered.index(step)-1)
            svg.append(f'<path d="M{u+5},{v:.2f} L{u+23},{pos:.2f}" stroke="{colors[i]}"/>')
            label(u+27, pos+5, f"{aee[step][end]:.4f}", color=colors[i])
(out/"matched.svg").write_text("\n".join(svg+["</g></svg>", ""]))
