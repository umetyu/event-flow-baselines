"""Check whether saved S23 affine coefficients depend on the event window.

Run from the S23 code directory in the training environment, with EVFLOW_DATA
set as for training. Read-only, CPU only. Prints one CSV, no raw event data.
"""
import copy
import csv
from pathlib import Path
import sys

import torch

from configs.parser import YAMLParser
from dataloader.h5 import H5Loader
from models.model import EVFlowNet
from utils.utils import model_input


def config(name):
    return YAMLParser('configs/exp/' + name + '.yml').config


def sample(name, split):
    cfg = config(name)
    if split == 'od2':
        val = cfg['validation_extra']['od2']
        cfg['data']['path'] = YAMLParser.expand(val['path'])
        cfg['loader']['resolution'] = val['resolution']
    cfg['loader']['augment'] = []
    cfg['loader']['augment_prob'] = []
    ds = H5Loader(cfg, 6)
    batches = []
    for j in range(1, 5):
        ds.batch_row = [(len(f['events/ts']) - 1000) * j // 5 for f in ds.open_files]
        assert min(ds.batch_row) > 0
        batch = ds.custom_collate([ds[t] for t in range(8)])
        batches.append(model_input(batch, cfg['model'], 'cpu'))
    return torch.cat(batches)


@torch.no_grad()
def diagnose(net, stack):
    inputs = stack if net.hebbian is not None else stack[:, -1]
    before, hidden, params = [], [], []
    for x in inputs.split(4):
        if net.hebbian is not None:
            x = net.hebbian(x)
        u = net.multires_unet
        for layer in u.encoders:
            x = layer(x)
        for layer in u.resblocks[:-1]:
            x, _ = layer(x)
        block = u.resblocks[-1]
        assert block.norm is None and block.downsample is None and block.activation == torch.relu
        z = x + block.conv2(block.activation(block.conv1(x)))
        h = block(x)[0]
        torch.testing.assert_close(h, z.relu())
        before.append(z.amax().item())
        hidden.append(h)
        params.append(net.affine.fc(h.mean((2, 3))).tanh())
    h = torch.cat(hidden)
    a = torch.cat(params)
    return [len(a), (h.flatten(1).abs().amax(1) == 0).sum().item(), max(before),
            a.unique(dim=0).size(0), a.std(0).max().item(),
            (a - net.affine.fc.bias.tanh()).abs().max().item()]


def main():
    torch.set_num_threads(1)
    runs = Path('motion5.txt').read_text().splitlines()
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['run', 'checkpoint', 'split', 'windows', 'zero_bottlenecks',
                     'pre_relu_max', 'unique_affine_vectors', 'max_coefficient_sd', 'max_bias_error'])
    samples = {s: sample(runs[1], s) for s in ['train', 'od2']}
    for i in (2, 3, 5, 1):
        name = runs[i-1]
        net = EVFlowNet(copy.deepcopy(config(name)['model'])).eval()
        p, = Path('../runs', name, 'mlruns').glob('*/*/artifacts/model/data/model.pth')
        for label in ('minimum', '20', '200'):
            path = p if label == 'minimum' else p.parents[2] / 'checkpoints' / ('epoch_%04d.pth' % (int(label)-1))
            net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
            for split, stack in samples.items():
                writer.writerow([name[:6], label, split, *diagnose(net, stack)])
                sys.stdout.flush()


if __name__ == '__main__':
    main()
