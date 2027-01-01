"""Measure S21 pair strength on raw 1000-event windows. Run from the S21 code directory
with EVFLOW_DATA and PYTHONPATH=. set. Ground truth only for diagnostics. No hot-pixel filter or carry-over.
Each retained window has equal weight. These are not importance scores.
"""
import csv
from functools import lru_cache
import os
from pathlib import Path
import sys

import h5py
import numpy as np
import torch
from dataloader.h5 import sum_surfaces
from models.lateral import LateralPairs


def rank(x):
    _, idx, n = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(n) - n / 2)[idx]


def rho(x, y):
    a, b = rank(x), rank(y)
    if np.ptp(a) == 0 or np.ptp(b) == 0:
        return ''
    return float(np.corrcoef(a, b)[0, 1])


@torch.inference_mode()
def main():
    torch.set_num_threads(1)
    checkpoint, = Path('../runs').glob('s21_01*/mlruns/*/*/artifacts/model/data/model.pth')
    history, = Path('../metrics').glob('s21_01*seed0.csv')
    with history.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 200 and int(min(rows, key=lambda r: float(r['loss']))['epoch']) + 1 == 198
    weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
    taus = [.005, .020, .080]
    layer = LateralPairs(taus, 4, 'conv_oja').eval()
    layer.load_state_dict({'spatial_kernel': weights['hebbian.spatial_kernel']})
    writer = csv.writer(sys.stdout, lineterminator='\n')
    labels = ['5_20', '5_80', '20_80', '5', '20', '80']
    writer.writerow(['sequence','first_event','duration_ms','flow_end_index','gt_ms','covered','valid_pixels','speed_px_s',
                     *['abs_'+p for p in labels[:3]], *['masked_'+p for p in labels[:3]],
                     *['local_abs_rho_'+p for p in labels], *['local_share_rho_'+p for p in labels]])
    files = sorted((Path(os.environ['EVFLOW_DATA']) / 'MVSEC').glob('*_data.h5'))
    assert len(files) == 4
    for path in files:
        with h5py.File(path) as f:
            events, gt = f['events'], f['flow_dt1']
            names = sorted(gt.keys())
            @lru_cache(None)
            def stamp(i):
                return gt[names[i]].attrs['timestamp']
            ts = events['ts']
            for start in np.linspace(0, len(ts)-1000, 32, dtype=int):
                x,y,t,p = [events[k][start:start+1000] for k in ('xs','ys','ts','ps')]
                mid = (t[0]+t[-1])/2
                lo, hi = 0, len(names)-1
                if not stamp(lo) <= mid < stamp(hi):
                    continue
                while hi-lo > 1:
                    i = (lo+hi)//2
                    if stamp(i) <= mid:
                        lo = i
                    else:
                        hi = i
                dt = stamp(hi) - stamp(lo)
                assert dt > 0 and stamp(lo) <= mid < stamp(hi)
                covered = int(t[0] >= stamp(lo) and t[-1] <= stamp(hi))
                stack = sum_surfaces(torch.from_numpy(x.astype('int64')), torch.from_numpy(y.astype('int64')),
                                     t - f.attrs['t0'], torch.from_numpy(p.astype('float32')*2-1),
                                     (256,256), taus, 4)
                maps = layer(stack.unsqueeze(0))[0,6:].reshape(2,3,256,256)
                strength = maps.abs().double().sum(0).numpy()
                velocity = np.linalg.norm(gt[names[hi]][:].astype(float), axis=0)/dt
                active = stack[-1].sum(0).numpy() > 0
                mask = active & np.isfinite(velocity) & (velocity > 0)
                if mask.sum() < 50:
                    continue
                v = velocity[mask]
                pair = strength[:,mask]
                a,b,c = pair
                features = np.vstack([pair,(a+b)/2,(a+c)/2,(b+c)/2])
                den = pair.sum(0)
                ok = den > 0
                writer.writerow([path.name.split('_data')[0], start, (t[-1]-t[0])*1000, hi, dt*1000,
                                 covered, len(v), v.mean(), *strength.sum((1,2)), *pair.sum(1),
                                 *[rho(v,u) for u in features],
                                 *[rho(v[ok],u[ok]/den[ok]) for u in features]])
                sys.stdout.flush()


if __name__ == '__main__':
    main()
