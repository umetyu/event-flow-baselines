"""Diagnostic on saved select_interval.py predictions, not a new trained model.

Run python3 analysis/flow/affine_projection.py interval133.npz interval966.npz
from the repository root. To reproduce the archives, run select_interval.py
separately for each index with its idxs line set to idxs = [133] or [966].
The two available frames were chosen for illustration, not random sampling.
Never pass GT data or the scoring mask to the projection.
"""
import csv
import sys

import numpy as np


def project(flow, active):
    y, x = np.indices(active.shape)
    a = np.stack([x/(active.shape[1]-1)*2-1, y/(active.shape[0]-1)*2-1,
                  np.ones(active.shape)], axis=-1)
    coeff, _, rank, _ = np.linalg.lstsq(a[active], flow[:, active].T, rcond=None)
    assert rank == 3
    return (a @ coeff).transpose(2, 0, 1)


def compare(z):
    mask = z['events'].sum(0) > 0
    dense, ad = z['voxel'], z['ad']
    base = project(dense, mask)
    # The residual contains everything outside the affine subspace, including errors.
    # This does not replace the six internal coefficients of the S17 head.
    combined = base + (ad - project(ad, mask))
    valid = z['valid'].astype(bool)
    assert mask[valid].all()
    errors = [np.linalg.norm((u-z['gt'])[:, valid], axis=0).mean()
              for u in (dense, z['aff'], ad, base, combined)]
    return ['indoor_flying1', int(z['idx']), *z['interval'], mask.sum(), valid.sum(),
            *[f'{x:.7f}' for x in errors]]


if __name__ == '__main__':
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['sequence','index','start_s','end_s','fit_pixels','score_pixels',
                     'direct','affine','s17','projected_direct','projected_direct_plus_s17_residual'])
    for archive in sys.argv[1:]:
        with np.load(archive) as z:
            writer.writerow(compare(z))
