"""Check S24 or S25 configurations against real training and dt1 data."""
import argparse
from pathlib import Path

import torch
from check13 import EVFlowNet, H5Loader, EventWarping, model_input, YAMLParser, device, mv
from models.affine_meter import AffineMeter


def probe(name):
    torch.manual_seed(0)
    cfg = YAMLParser("configs/exp/" + name + ".yml").config
    m = cfg['model']
    model = EVFlowNet(m.copy()).to(device).train()
    ds = H5Loader(cfg, m['num_bins'])
    batches = iter(torch.utils.data.DataLoader(ds, batch_size=8, collate_fn=ds.custom_collate))
    opt = torch.optim.Adam(model.parameters(), lr=cfg['optimizer']['lr'])
    if model.hebbian is not None:
        model.hebbian.monitor = True
    meter = AffineMeter()
    for step in range(4):
        fn = EventWarping(cfg, device)
        opt.zero_grad()
        for _ in range(10):
            b = next(batches)
            x = model_input(b, m, device)
            out = model(x, b['event_cnt'].to(device))
            fn.event_flow_association(out['flow'], b['event_list'].to(device),
                                      b['event_list_pol_mask'].to(device), b['event_mask'].to(device))
        loss = fn()
        assert fn.num_events == 10000 and torch.isfinite(loss)
        loss.backward()
        kernel = getattr(model.hebbian, "spatial_kernel", None)
        spread = meter.observe(model)
        if step == 3:
            assert model.affine.fc.weight.grad.norm() > 0
            if kernel is not None:
                assert kernel.grad is not None and (kernel.grad.flatten(1).norm(dim=1) > 0).all()
                print("CONV_GRAD", name, float(kernel.grad.norm()))
            assert spread > 0
            assert model.multires_unet.encoders[0].conv2d.weight.grad.norm() > 0
            meter.flush(None, name, 1)
            if model.hebbian is not None:
                print("ACTIVATIONS", name, model.hebbian.take_counts())
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 100, error_if_nonfinite=True)
        print(name[:6], step+1, float(loss.detach()/8), float(grad))
        opt.step()
        if kernel is not None and step == 3:
            delta = float((kernel.detach() - 1/9).abs().max())
            assert delta > 0
            print("CONV_DELTA", step+1, delta)
    val = mv(cfg)
    restored = EVFlowNet(val['model'].copy()).to(device).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    loader = H5Loader(val, m['num_bins'])
    with torch.inference_mode():
        b = loader.custom_collate([loader[0]])
        pred = restored(model_input(b, m, device), b['event_cnt'].to(device))
        blocks = restored.multires_unet.resblocks
        assert len(blocks) == 2 and blocks[-1].leaky_output
        assert getattr(blocks[0], 'leaky_output', False) == name.startswith('s25_')
        assert torch.isfinite(pred['flow'][-1]).all()
        print('MVSEC_OK', name)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--both', action='store_true')
    both = parser.parse_args().both
    runs = Path('affine_both.txt' if both else 'affine_retry.txt').read_text().splitlines()
    assert len(runs) == (1 if both else 2)
    for run in runs:
        probe(run)
    print('S25_OK' if both else 'S24_OK')
