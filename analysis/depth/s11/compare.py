"""Plot S11 inverse depths on identical valid pixels with a common colour scale."""
import argparse
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr

parser = argparse.ArgumentParser()
parser.add_argument("results", type=Path, help="Directory containing DepthGN-maps.npz and the per-frame CSV")
parser.add_argument("gt", type=Path, help="if1_gt10.npz from check_gt.py")
parser.add_argument("camera", type=Path, help="Original depth.npz from extract.py or its idx and image fields")
parser.add_argument("out", type=Path)
args = parser.parse_args()
args.out.mkdir(exist_ok=True, parents=True)
pred = np.load(args.results / "DepthGN-maps.npz")
gt = np.load(args.gt)
ref = np.load(args.camera)
assert np.array_equal(ref["idx"], pred["idx"]) and np.array_equal(gt["frame_id"], pred["idx"])
assert np.allclose(gt["aps_ts"]-gt["t0"], pred["t"], atol=1e-6, rtol=0)
with (args.results / "DepthGN-GT-frames.csv").open(encoding="utf-8-sig") as f:
    rows = [r for r in csv.DictReader(f) if r["region"] == "valid"]
navy, muted, missing = "#112F46", "#425D70", "#535C69"
cmap = mpl.colors.LinearSegmentedColormap.from_list(
    "inverse", ["#153B83","#397EC2","#94C9E7","#F5F5F1","#F9B891","#E76647","#A2222B"], N=513)
cmap.set_bad(missing)
scale = mpl.colors.Normalize(.4, 1.6, clip=True)
images = ref["image"]
tables = []
for j, frame in enumerate(pred["idx"]):
    depth = gt["depth_m"][j].astype(float)
    valid = (depth > 0) & np.isfinite(depth)
    maps = []
    for z in [np.divide(1.,depth,out=np.zeros_like(depth),where=valid),
              pred["rho6"][j].astype(float), pred["rho10"][j].astype(float)]:
        maps.append(np.where(valid, z/z[valid].mean(), np.nan))
    info = [f'{pred["t"][j]:.3f} s', f'GT offset  {(gt["gt_ts"][j]-gt["aps_ts"][j])*1000:+.1f} ms']
    for name, z in zip(["Fixed 80 ms GN0","Miconi GN0"], maps[1:]):
        row = next(r for r in rows if int(r["frame"])==frame and r["model"]==name)
        rank = spearmanr(maps[0][valid], z[valid]).statistic
        mae = np.abs(maps[0][valid]-z[valid]).mean()
        assert abs(rank-float(row["spearman"])) < 1e-6 and abs(mae-float(row["relative_inverse_depth_mae"])) < 1e-6
        info.append(f'Spearman {rank:+.2f}    ·    MAE {mae:.3f}')
    tables.append(([images[j]] + maps,info))
titles = ["Camera", "Ground truth", f'Fixed τ 80 ms  ·  Ep. {int(pred["epoch6"])}',
          f'Miconi  ·  Ep. {int(pred["epoch10"])}']
def draw(indices, name, dpi):
    w, side, stride = 14., 3.27, 3.67
    h = 1.28 + len(indices)*stride + .92
    fig = plt.figure(figsize=(w,h),facecolor="white")
    def label(x,y,s,sz,cl=navy,align="left",bold=False):
        fig.text(x/w,1-y/h,s,ha=align,va="center",fontsize=sz,color=cl,weight="bold" if bold else "normal")
    label(.25,.39,"Relative inverse depth",21,bold=True)
    label(w-.25,.39,"MVSEC   /   Indoor Flying 1     ·     Affine K = 1 + depth",12,muted,"right")
    fig.add_artist(mpl.lines.Line2D([.25/w,1-.25/w],[1-.73/h]*2,color="#CCD9E0",lw=.9))
    for col,title in enumerate(titles):
        x=.25+col*3.41
        label(x+side/2,1.01,title,13,navy,"center",True)
        for ri,j in enumerate(indices):
            y=1.28+stride*ri
            data,info=tables[j]
            ax=fig.add_axes([x/w,1-(y+side)/h,side/w,side/h])
            ax.set_axis_off()
            if col==0:
                ax.imshow(data[col],cmap="gray",vmin=0,vmax=255,interpolation="nearest")
            else:
                ax.imshow(data[col],cmap=cmap,norm=scale,interpolation="nearest")
            label(x+side/2,y+side+.17,info[col],11,muted,"center",col==0)
    y=h-.67
    cax=fig.add_axes([1.52/w,1-(y+.15)/h,7.5/w,.15/h])
    bar=fig.colorbar(mpl.cm.ScalarMappable(norm=scale,cmap=cmap),cax=cax,
                     orientation="horizontal",ticks=[.4,.6,.8,1,1.2,1.4,1.6])
    bar.ax.set_xticklabels(["≤0.4","0.6","0.8","1.0","1.2","1.4","≥1.6"])
    bar.ax.tick_params(labelsize=10.5,length=0,pad=4,colors=navy)
    bar.outline.set_visible(False)
    label(1.32,y+.075,"Farther",12,"#235796","right",True)
    label(9.2,y+.075,"Nearer",12,"#A2222B","left",True)
    fig.add_artist(mpl.patches.Rectangle((11.1/w,1-(y+.18)/h),.20/w,.20/h,transform=fig.transFigure,color=missing))
    label(11.44,y+.075,"No valid GT",11.5,muted)
    fig.savefig(args.out/name,dpi=dpi)
    plt.close(fig)

draw([3,5,8],"S11-depth-comparison.png",150)
draw([3,5,8],"preview.png",80)
for j,frame in enumerate(pred["idx"]):
    draw([j],f'S11-frame-{frame:04d}.png',150)
