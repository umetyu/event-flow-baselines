"""Evaluate actual S15/S17 checkpoint inputs on the fixed ten IF1 frames. GT is read only for scoring."""
import os
from pathlib import Path

import numpy as np
import torch

from configs.parser import YAMLParser
from dataloader.h5 import H5Loader
from models.model import EVFlowNet
from train_flow import build_validation_sets
from utils.utils import model_input


def samples(cfg, indices):
    model = cfg['model']
    loader = H5Loader(cfg, model['num_bins'])
    file = loader.open_files[0]
    assert Path(file.filename).name == 'indoor_flying1_data.h5'
    times = np.array(loader.open_files_flowmaps[0].ts) - file.attrs['t0']
    data = []
    # Replay the hot-pixel history on the ordinary dt1 grid.
    for i in range(max(indices)+1):
        assert int(loader.batch_row[0]) == i
        item = loader[0]
        if i in indices:
            batch = loader.custom_collate([item])
            data.append((model_input(batch, model, 'cpu'), batch['event_cnt']))
    return data, times[indices]


def main():
    torch.set_num_threads(2)
    dest = Path(os.environ['DEPTH_OUTPUT'])
    epoch = int(os.environ['DEPTH_EPOCH'])
    assert epoch in (0, 20, 50, 100, 150, 200)
    stage = os.environ.get("DEPTH_STAGE", "s15")
    manifest, expected = {"s15": ("lateral10.txt", 6), "s17": ("tied2.txt", 2), "s18": ("angular2.txt", 2)}[stage]
    names = [n for n in Path(manifest).read_text().splitlines() if n.startswith(stage+"_")]
    assert len(names) == expected
    ids = np.array([450, 700, 950, 977, 1000, 1030, 1061, 1300, 1550, 1800])
    result = dict(idx=ids, names=np.array(names))
    cache = {}
    for i, name in enumerate(names, 1):
        cfg = YAMLParser(f'configs/exp/{name}.yml').config
        val = next(v for k, _, v in build_validation_sets(cfg) if k == 'aee_mvsec_dt1')
        key = val['model']['encoding']
        if key not in cache:
            cache[key], times = samples(val, ids)
            counts = np.stack([c[0].numpy() for _, c in cache[key]])
            if 'counts' in result:
                np.testing.assert_array_equal(counts, result['counts'])
                np.testing.assert_array_equal(times, result['t'])
            result.update(counts=counts, t=times)
        model = EVFlowNet(val['model'].copy())
        if epoch:
            run = Path.cwd().parent/'runs'/name
            ckpt, = run.glob(f'mlruns/*/*/artifacts/checkpoints/epoch_{epoch-1:04d}.pth')
            model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True), strict=True)
        model.cuda().eval()
        with torch.inference_mode():
            rho = np.stack([model(x.cuda(), c.cuda())['relative_inverse_depth'][0, 0].cpu().numpy()
                            for x, c in cache[key]])
        assert rho.shape == (10, 256, 256) and np.isfinite(rho).all() and rho.min() > 0
        np.testing.assert_allclose(rho.mean((1, 2)), 1, atol=1e-4)
        result[f'rho{i}'] = rho
        result[f'epoch{i}'] = epoch
        print(name, epoch, float(rho.std()))
    np.savez_compressed(dest/'depth.npz', **result)


if __name__ == '__main__':
    main()
