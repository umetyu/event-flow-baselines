"""Exploratory frozen-prediction check. Inputs from extract.py and check_gt.py."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.stats import spearmanr


def pairs(a):
    return np.concatenate([np.abs(np.diff(a,axis=k)).ravel() for k in (0,1)])


def coarse(a, factor):
    # Block means, then bilinear interpolation with pixel centres aligned.
    h,w = a.shape
    low = a.reshape(h//factor,factor,w//factor,factor).mean(axis=(1,3))
    return map_coordinates(low, (np.indices((h,w))+.5)/factor-.5, order=1, mode="nearest")


def reconstruct_flow(rho, flow):
    # Equivalent to models.model.relative_depth_flow, after the per-window scale.
    # Fit only to saved predictions. Neither ground truth enters the fit.
    h,w = rho.shape
    y,x = np.mgrid[-1:1:complex(0,h),-1:1:complex(0,w)]
    def basis(r):
        rx,ry = .5*(r-1)*x,.5*(r-1)*y
        zero = np.zeros_like(r)
        return np.stack([[x+rx,y,r,zero,rx,zero],
                         [ry,zero,zero,x,y+ry,r]],axis=0).transpose(0,2,3,1)
    A = basis(rho).reshape(-1,6)
    coefs,_,rank,_ = np.linalg.lstsq(A,flow.ravel(),rcond=None)
    assert rank==6 and np.max(np.abs(A@coefs-flow.ravel())) < 1e-4
    return lambda r: basis(r) @ coefs


def save(path, rows):
    with path.open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def evaluate(z,gt,out):
    assert np.array_equal(z["idx"],gt["frame_id"])
    assert np.allclose(gt["aps_ts"]-gt["t0"],z["t"],atol=1e-6,rtol=0)
    counts=z["counts"].sum(axis=1)
    images=z["image"].astype(float)
    flow_gt=z["gt"]
    flow_valid=z["valid"]
    depth=gt["depth_m"].astype(float)
    rows=[]
    for i,name in [(6,"Fixed 80 ms"),(10,"Miconi")]:
        pred=z[f"rho{i}"].astype(float)
        flows=z[f"flow{i}"]
        for j,frame in enumerate(z["idx"]):
            m=np.isfinite(depth[j]) & (depth[j]>0)
            active=counts[j]>0
            g=np.divide(1,depth[j],out=np.full_like(depth[j],np.nan),where=m)
            g/=g[m].mean()
            # Adjacent pixel pairs with <2% difference in measured depth.
            flat=pairs(np.log(g)) < np.log(1.02)
            contrast=pairs(images[j])
            lo,hi=np.percentile(contrast[flat],[25,75])
            assert hi>lo
            weak=flat & (contrast<=lo)
            strong=flat & (contrast>=hi)
            # At least one active endpoint in a horizontal/vertical pair.
            hit=np.concatenate([(active[:,1:]|active[:,:-1]).ravel(),
                                (active[1:,:]|active[:-1,:]).ravel()])
            field=reconstruct_flow(pred[j],flows[j])
            for factor in (1,2,4,8,0):
                r=pred[j] if factor==1 else coarse(pred[j],factor) if factor else np.ones_like(g)
                q=r/r[m].mean()
                grad=pairs(q)
                aee=np.linalg.norm(field(r)-flow_gt[j],axis=0)[flow_valid[j]].mean()
                if factor==1:
                    assert abs(aee-z[f"aee{i}"][j])<1e-5
                rows.append(dict(model=name,epoch=int(z[f"epoch{i}"]),frame=frame,
                    pooling=factor if factor else "uniform",event_fraction=active.mean(),
                    weak_pairs=weak.sum(),strong_pairs=strong.sum(),
                    hit_weak=hit[weak].mean(),hit_strong=hit[strong].mean(),
                    gt_jump_weak=pairs(g)[weak].mean(),gt_jump_strong=pairs(g)[strong].mean(),
                    pred_jump_weak=grad[weak].mean(),pred_jump_strong=grad[strong].mean(),
                    abs_dev_on=np.abs(q[m&active]-1).mean(),abs_dev_off=np.abs(q[m&~active]-1).mean(),
                    depth_mae=np.abs(q[m]-g[m]).mean(),
                    rank=spearmanr(q[m],g[m]).statistic if factor else "",
                    flow_aee=aee))
    save(out/"edge-frames.csv",rows)
    summary=[]
    for model in dict.fromkeys(r["model"] for r in rows):
        group=[r for r in rows if r["model"]==model]
        original=[r for r in group if r["pooling"]==1]
        for factor in (1,2,4,8,"uniform"):
            rr=[r for r in group if r["pooling"]==factor]
            means={k:np.mean([r[k] for r in rr]) if rr[0][k]!="" else "" for k in list(rr[0])[4:]}
            wins={k+"_wins":sum(r[k]<o[k] for r,o in zip(rr,original)) for k in ("depth_mae","flow_aee")}
            summary.append(dict(model=model,epoch=rr[0]["epoch"],pooling=factor,**means,**wins))
    save(out/"edge-summary.csv",summary)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("predictions",type=Path)
    ap.add_argument("gt",type=Path)
    ap.add_argument("out",type=Path)
    args=ap.parse_args()
    with np.load(args.predictions) as z,np.load(args.gt) as gt:
        evaluate(z,gt,args.out)
