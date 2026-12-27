"""Plot measured relative depth against IF1 reference maps locally. Keep outputs private."""
import argparse
import csv
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np
from scipy.stats import spearmanr

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("prediction", type=Path, help="S17 gt-JOB/depth.npz or Voxel-only subset")
parser.add_argument("reference", type=Path, help="if1_gt10.npz")
parser.add_argument("dest", type=Path, help="Private directory outside the repository")
args = parser.parse_args()
root = Path(__file__).resolve().parents[3]
out = args.dest.resolve()
if out.is_relative_to(root):
    raise ValueError("Choose a private destination outside the Git repository")
out.mkdir(parents=True, exist_ok=True)
z, gt = np.load(args.prediction), np.load(args.reference)
name = "s17_01_evflownet-voxel5-ad1-tied_w1000_seed0"
assert z["names"][0] == name and int(z["epoch1"]) == 100
np.testing.assert_array_equal(gt["frame_id"], z["idx"])
np.testing.assert_allclose(gt["aps_ts"] - gt["t0"], z["t"], atol=1.e-6, rtol=0)
with (root/"report_data/kuma/metrics/gt-s17-ep100-frames.csv").open(encoding="utf-8-sig") as f:
    scores = {int(r["frame"]): r for r in csv.DictReader(f) if r["region"] == "valid" and r["model"] == name}
assert len(scores) == len(z["idx"]) == 10
samples = {}
for j, frame in enumerate(z["idx"]):
    r = scores[frame]
    assert int(r["gt_index"]) == gt["gt_index"][j] and int(r["epoch"]) == 100
    assert abs(float(r["time_s"]) - z["t"][j]) < 1.e-6
    d = gt["depth_m"][j].astype(float)
    p = z["rho1"][j].astype(float)
    assert d.shape == p.shape == (256, 256) and np.all(np.isfinite(p) & (p>0))
    mask = np.isfinite(d) & (d > 0)
    assert mask.sum() == int(r["n_px"])
    g = np.full_like(d, np.nan)
    g[mask] = 1 / d[mask]
    # Identical to the evaluation, except the full prediction remains visible.
    p /= p[mask].mean()
    g /= g[mask].mean()
    mae = np.abs(p[mask]-g[mask]).mean()
    base = np.abs(1-g[mask]).mean()
    corr = spearmanr(p[mask],g[mask]).statistic
    np.testing.assert_allclose([mae,base,corr], [float(r[k]) for k in
        ["relative_inverse_depth_mae","uniform_mae","spearman"]], atol=1.e-7, rtol=0)
    samples[int(frame)] = (p, g, mae, base, corr, z["t"][j])

ink, muted, bg = "#132D41", "#41576A", "#FFFFFF"
plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink,"figure.facecolor":bg})
colors = ["#102c64","#1a61a1","#50abc5","#afdeea","#f7f5e9","#fbc27a","#f37944","#c53628","#740028"]
shade="#9199a3"

def plot(frames, cols, inverse, suffix, dpi=160):
    rows = len(frames)//cols
    width, height = cols*6.55+.25, 1.44+rows*3.69+.73
    fig = plt.figure(figsize=(width,height))
    def txt(x,y,s,size,**kw):
        fig.text(x/width, 1-y/height, s, va="center",fontsize=size,**kw)
    def axes(x,y,w,h):
        return fig.add_axes([x/width,1-(y+h)/height,w/width,h/height])
    kind = "Relative inverse depth" if inverse else "Relative depth"
    txt(.25,.28,kind,16,weight="bold")
    txt(.25,.59,"S17 Voxel    /    Epoch 100    /    MVSEC Indoor Flying 1",10,color=muted)
    cmap = LinearSegmentedColormap.from_list("depth", colors if inverse else colors[::-1], 257)
    cmap.set_bad(shade)
    norm = TwoSlopeNorm(vcenter=1.,vmin=.25 if inverse else .5,vmax=2 if inverse else 3)
    cb=axes(.89,.85,4.88,.115)
    cb.imshow(np.linspace(0,1,257)[None,:],cmap=cmap,aspect="auto")
    cb.set_axis_off()
    txt(.25,.906,"Far" if inverse else "Near",9,weight="bold")
    txt(5.96,.906,"Near" if inverse else "Far",9,weight="bold")
    for q in ([.25,.5,.75,1,1.5,2] if inverse else [.5,.75,1,1.5,2,3]):
        txt(.89+4.88*norm(q),1.113,f"{q:g}",8.5,ha="center",color=muted)
    if cols==2:
        txt(6.8,.44,"MAE and rank correlation use relative inverse depth.",10,color=muted)
        txt(6.8,.76,"Scores use only pixels with valid ground truth.",10,color=muted)
        txt(6.8,1.08,"Both panels use the same color scale across all frames.",10,color=muted)
    for n,i in enumerate(frames):
        a,b,mae,base,corr,time = samples[i]
        x=.25+6.55*(n%cols)
        y=1.52+3.69*(n//cols)
        txt(x,y,f"Frame {i}   ·   {time:.2f} s",10.4,weight="bold")
        txt(x+6.04,y,f"MAE  {mae:.3f}     Spearman  {corr:+.3f}",9.2,ha="right",color=muted)
        for k,(v,title) in enumerate([(a,"S17 Voxel"),(b,"Ground truth")]):
            left=x+3.075*k
            txt(left+1.48,y+.27,title,10,ha="center",weight="bold")
            ax=axes(left,y+.45,2.96,2.96)
            ax.imshow(v if inverse else 1/v, cmap=cmap,norm=norm,interpolation="nearest",origin="upper")
            ax.set_axis_off()
    txt(.25,height-.59,"Gray marks missing ground truth. Colors saturate at the scale limits.",9,color=muted)
    txt(.25,height-.335,("Inverse depth is normalized to mean 1 on valid pixels in each frame." if inverse
        else "Depth is the reciprocal of normalized inverse depth, in relative units."),9,color=muted)
    fig.savefig(out/f"S17-Voxel-100-{suffix}.png",dpi=dpi)
    plt.close(fig)

# Frames with the greatest MAE gain and loss relative to uniform inverse depth.
by_gain = sorted(samples,key=lambda i:samples[i][3]-samples[i][2])
pair = [by_gain[-1],by_gain[0]]
plot(pair,1,True,"preview")
plot(list(samples),2,True,"inverse")
plot(list(samples),2,False,"depth")
print("Verified 10 frame pairs, sample frames",pair)
print("Mean scores", np.mean([v[2:5] for v in samples.values()], axis=0))
