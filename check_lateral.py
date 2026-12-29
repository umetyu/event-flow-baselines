"""Check all ten production configurations against real training and dt1 data."""
from pathlib import Path

import torch
from check13 import EVFlowNet, H5Loader, EventWarping, model_input, YAMLParser, device, mv
from models.depth_meter import DepthMeter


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
    meter = DepthMeter()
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
        if kernel is not None:
            assert kernel.grad is not None and torch.isfinite(kernel.grad).all()
            assert (kernel.grad.flatten(1).norm(dim=1) > 0).all()
            print("CONV_GRAD", step+1, float(kernel.grad.norm()))
        if model.hebbian is None:
            meter.observe(model)
            if step == 3:
                assert model.multires_unet.preds[-1][1].conv2d.weight.grad.norm() > 0
                if m.get('depth_composition') in ('legacy', 'angular'):
                    assert model.affine.translation is None and model.affine.fc.weight.grad.norm() > 0
                else:
                    assert model.affine.translation.weight.grad.norm() > 0
                assert out['relative_inverse_depth'].std() > 0
                meter.flush(None, name, 1)
        elif step == 3:
            with torch.no_grad():
                edges = model.hebbian(x)[:, 6:]
            assert torch.isfinite(edges).all() and edges.max() > 0
            print('PAIRS', name, float(edges.min()), float(edges.max()),
                  int((edges < 0).sum()), model.hebbian.take_counts())
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 100, error_if_nonfinite=True)
        print(name[:6], step+1, float(loss.detach()/8), float(grad))
        opt.step()
        if kernel is not None:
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
        if model.hebbian is None:
            rho = pred['relative_inverse_depth']
            assert rho.shape == (1, 1, 256, 256) and torch.isfinite(rho).all() and rho.min() > 0
            assert torch.allclose(rho.mean(), rho.new_tensor(1.)) and rho.std() > 0
        assert torch.isfinite(pred['flow'][-1]).all()
        print('MVSEC_OK', name)


if __name__ == '__main__':
    for run in Path('lateral10.txt').read_text().splitlines():
        probe(run)
    print('S14_S15_OK')
