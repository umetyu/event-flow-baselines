"""Diagnostic only. Read extract.py output and aligned IF1 depth samples."""
import csv
import sys
from pathlib import Path
import numpy as np


def design(x, y, r, kind):
    # Coefficients absorb conversion from window displacement to dt1 pixels.
    z, o = np.zeros_like(x), np.ones_like(x)
    if kind == 'legacy':
        rx, ry = (r-1)*x/2, (r-1)*y/2
        rows = [[x+rx, y, r, z, rx, z], [ry, z, z, x, y+ry, r]]
    else:
        rows = [[x, y, o, z, z, z], [z, z, z, x, y, o]]
        if kind == 'split':
            rows[0] += [-r, z, x*r]
            rows[1] += [z, -r, y*r]
    return np.array(rows).transpose(2, 0, 1)


def fit(a, b):
    return np.linalg.lstsq(a.reshape(-1,a.shape[-1]), b.ravel(), rcond=None)[0]


def aee(x, y):
    return np.linalg.norm(x-y, axis=-1).mean()


def evaluate(z, g):
    assert np.array_equal(z['idx'], g['frame_id'])
    np.testing.assert_allclose(z['t'], g['aps_ts']-g['t0'], atol=1e-6, rtol=0)
    h,w = z['valid'].shape[-2:]
    for j,idx in enumerate(z['idx']):
        depth = g['depth_m'][j].astype(float)
        m = z['valid'][j] & np.isfinite(depth) & (depth>0)
        v,u = np.nonzero(m)
        x,y = 2*u/(w-1)-1, 2*v/(h-1)-1
        r = 1/depth[m]
        r /= (1/depth[np.isfinite(depth) & (depth>0)]).mean()
        target = z['gt'][j][:,m].T
        fold = (u//16)%2 + 2*((v//16)%2)
        row = dict(frame=idx, pixels=len(x), gt_offset_ms=1000*(g['gt_ts'][j]-g['aps_ts'][j]))
        def cv(kind, rho):
            # Per-frame spatial cross-validation with 16x16 tiles.
            a = design(x,y,rho,kind)
            result = np.zeros_like(target,dtype=float)
            for f in range(4):
                test = fold == f
                assert test.any() and (~test).any()
                result[test] = a[test] @ fit(a[~test],target[~test])
            return aee(result, target)
        row['mean_gt_x'],row['mean_gt_y'] = target.mean(axis=0)
        row['zero'] = aee(target,0)
        row['affine'] = cv('affine',r)
        row['legacy_gt'] = cv('legacy',r)
        row['split_gt'] = cv('split',r)
        for i in (6,10):
            rho = z[f'rho{i}'][j][m].astype(float)
            row[f'split_pred{i}'] = cv('split',rho)
            # Recover the actual network coefficients from its own outputs.
            flow = z[f'flow{i}'][j][:,m].T
            a = design(x,y,rho,'split')
            coeff = fit(a, flow)
            assert np.max(np.abs(a@coeff-flow)) < 1e-4
            uniform = design(x,y,np.ones_like(x),'split') @ coeff
            row[f'network{i}'] = aee(flow,target)
            row[f'uniform{i}'] = aee(uniform,target)
            row[f'mean_x{i}'],row[f'mean_y{i}'] = flow.mean(axis=0)
            # S11 also lies in this basis, but these are not its native coefficients.
            for key,val in zip(('a','b','c','d','e','f','tx','ty','tz'),coeff):
                row[f'{key}{i}'] = val
            # Remove a constant 2D bias estimated on complementary tiles.
            corrected = flow.copy()
            for f in range(4):
                test = fold == f
                corrected[test] -= (flow-target)[~test].mean(axis=0)
            row[f'offset_corrected{i}'] = aee(corrected,target)
            row[f'depth_effect{i}'] = aee(flow,uniform)
        yield row


if __name__ == '__main__':
    with np.load(sys.argv[1]) as z, np.load(sys.argv[2]) as g:
        print('epochs',int(z['epoch6']),int(z['epoch10']))
        rows = list(evaluate(z,g))
    with Path(sys.argv[3]).open('w', newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for k in list(rows[0])[3:]:
        print(k, round(np.mean([r[k] for r in rows]),5))
