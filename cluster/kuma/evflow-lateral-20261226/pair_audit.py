"""Count negative *updates* separately from negative final maps in real training inputs."""
import csv
from pathlib import Path

import torch
from torch.nn import functional as F

from check13 import H5Loader, YAMLParser, model_input, device
from models.lateral import LateralPairs


def main():
    cfg = YAMLParser('configs/exp/'+Path('lateral10.txt').read_text().splitlines()[1]+'.yml').config
    data = H5Loader(cfg, 6)
    batches = iter(torch.utils.data.DataLoader(data, batch_size=8, collate_fn=data.custom_collate))
    counts = {}
    for _ in range(64):
        x = model_input(next(batches), cfg['model'], device)
        levels = x.unflatten(2, (2, 3)).log1p()
        a = torch.diff(levels, dim=1, prepend=torch.zeros_like(levels[:, :1])).tanh()
        for rule in ['pixel', 'spatial']:
            if rule == 'spatial':
                a = F.avg_pool2d(a.flatten(0, 2), 3, 1, 1, count_include_pad=False).reshape_as(a)
            delta = LateralPairs.products(a)/4
            final = delta.sum(1)
            torch.testing.assert_close(final.flatten(1, 2), LateralPairs([.005,.02,.08],4,rule)(x)[:,6:])
            vals = [t.movedim(-3, 0).flatten(1).sum(1) for t in
                    (delta>0,delta<0,(-delta).clamp_min(0),delta.abs(),final<0,final>0)]
            counts[rule] = counts.get(rule, 0) + torch.stack([v.double() for v in vals])
    with open('../pair-audit.csv', 'w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['rule','tau_ms','windows','pos_updates','neg_updates','neg_abs_share','neg_final','pos_final'])
        for rule, data in counts.items():
            for pair, (pos, neg, mass, total, nf, pf) in zip(['5-20','5-80','20-80'],data.T.tolist()):
                writer.writerow([rule, pair, 512, int(pos), int(neg), mass/total, int(nf), int(pf)])


if __name__ == '__main__':
    main()
