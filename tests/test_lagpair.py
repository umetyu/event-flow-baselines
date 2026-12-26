import unittest
from pathlib import Path

import torch
import yaml

from experiments.matrix import build
from models.lateral import LateralPairs


class LagTest(unittest.TestCase):
    def test_control(self):
        cfg = build()[0]
        name = Path("lagpair.txt").read_text().strip()
        run = cfg[name]
        self.assertEqual(run, yaml.safe_load(Path("configs/exp", name+".yml").read_text()))
        run["experiment"] = "step14"
        run["model"]["trace_fusion"]["lateral"] = "spatial"
        self.assertEqual(run, cfg["s14_03_evflownet-multi-spatial_w1000_seed0"])

    def test_causality(self):
        lag = LateralPairs([.005,.02,.08], 4, "lagpair")
        for i, j, channel in [(0,1,6),(0,2,7),(1,2,8)]:
            # At centre, the spatial average sees the older neighbour and
            # the more recent centre event, each weighted by 1/9.
            x = torch.zeros(2,4,6,5,5)
            x[0,1:,j,2,1] = 1
            x[0,2:,i,2,2] = 1
            x[1,1:,i,2,1] = 1
            x[1,2:,j,2,2] = 1
            y = lag(x)
            torch.testing.assert_close(y[:,:6], x[:,-1])
            torch.testing.assert_close(y[0,channel,2,2], torch.tensor((.6/9)**2/4))
            self.assertEqual(y[1,6:].count_nonzero(), 0)
            self.assertEqual(y[:,9:].count_nonzero(), 0)
            self.assertEqual(lag(torch.zeros_like(x)).count_nonzero(), 0)
            x[0,2:,i,2,2] = 0
            x[0,1:,i,2,2] = 1
            self.assertEqual(lag(x)[:,6:].count_nonzero(), 0)
            x[0,1:,i,2,2] = 0
            x[0,3:,i,2,2] = 1
            self.assertEqual(lag(x)[:,6:].count_nonzero(), 0)
