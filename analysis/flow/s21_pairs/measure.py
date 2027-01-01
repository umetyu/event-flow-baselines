"""Measure S21 pair strength on raw 1000-event windows. Run from the S21 code directory
with EVFLOW_DATA and PYTHONPATH=. set. No GT, hot-pixel filtering or cross-window state.
Each window and each sequence has equal weight. These are not importance scores.
"""
import csv
import os
from pathlib import Path
import sys

import h5py
import numpy as np
import torch
from dataloader.h5 import sum_surfaces
from models.lateral import LateralPairs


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
    writer.writerow(['sequence', 'first_event', 'abs_5_20', 'abs_5_80', 'abs_20_80'])
    files = sorted((Path(os.environ['EVFLOW_DATA']) / 'MVSEC').glob('*_data.h5'))
    assert len(files) == 4
    for path in files:
        with h5py.File(path) as f:
            events = f['events']
            for start in np.linspace(0, len(events['ts']) - 1000, 32, dtype=int):
                x, y, t, p = (events[k][start:start+1000] for k in ('xs','ys','ts','ps'))
                assert set(np.unique(p)) <= {0, 1}
                stack = sum_surfaces(torch.from_numpy(x.astype('int64')), torch.from_numpy(y.astype('int64')),
                                     t - f.attrs['t0'], torch.from_numpy(p.astype('float32')*2-1),
                                     (256, 256), taus, 4)
                maps = layer(stack.unsqueeze(0))[0, 6:].reshape(2, 3, 256, 256)
                size = maps.abs().double().sum(dim=(0, 2, 3))
                assert torch.isfinite(size).all() and size.sum() > 0
                writer.writerow([path.name.split('_data')[0], start, *size.tolist()])


if __name__ == '__main__':
    main()
