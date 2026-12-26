import copy
import unittest
from pathlib import Path

import torch
import yaml
from experiments.matrix import build
from models.model import EVFlowNet, relative_depth_flow


class TiedTest(unittest.TestCase):
    def test_zero_correction(self):
        params = torch.randn(2, 6)
        logits = torch.randn(2, 1, 7, 9)
        baseline = relative_depth_flow(params, logits, torch.zeros(2,3), centered=True)
        tied = relative_depth_flow(params, logits)
        torch.testing.assert_close(tied, baseline)

    def test_configs(self):
        configs = build()[0]
        for n, ref in zip(Path('tied2.txt').read_text().splitlines(), ('s15_02_', 's15_05_')):
            cfg = copy.deepcopy(configs[n])
            self.assertEqual(cfg, yaml.safe_load(Path('configs/exp', n+'.yml').read_text()))
            net = EVFlowNet(copy.deepcopy(cfg['model']))
            self.assertIsNone(net.affine.translation)
            self.assertTrue(net.depth_gn_zero)
            self.assertEqual(net.depth_pool, 1)
            cfg['experiment'] = 'step15'
            self.assertEqual(cfg['model'].pop('depth_composition'), 'legacy')
            cfg['model']['depth_composition'] = 'centered'
            self.assertEqual(cfg, next(v for k,v in configs.items() if k.startswith(ref)))
