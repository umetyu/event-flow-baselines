"""Measure loss scales using S12 checkpoints, without updating them."""
from pathlib import Path
import torch
from check13 import EVFlowNet, H5Loader, EventWarping, model_input, YAMLParser, device, mv
from loss.depth_tv import depth_tv, window_tv


def probe(name, weight, warm):
    torch.manual_seed(0)
    c = YAMLParser("configs/exp/" + name + ".yml").config
    m = c['model']
    model = EVFlowNet(m.copy())
    if warm:
        run = Path.cwd().parents[1] / 'evflow-split-20261225' / 'runs' / name
        ckpt, = run.glob('mlruns/*/*/artifacts/checkpoints/last_state.pth')
        state = torch.load(ckpt,map_location='cpu',weights_only=False)
        model.load_state_dict(state['model'],strict=True)
        print('S12 checkpoint',name,int(state['epoch'])+1)
        del state
    model.to(device).train()
    ds = H5Loader(c,m['num_bins'])
    batches = iter(torch.utils.data.DataLoader(ds,batch_size=8,collate_fn=ds.custom_collate))
    opt = torch.optim.Adam(model.parameters(),lr=c['optimizer']['lr'])
    head = model.multires_unet.preds[-1][1].conv2d.weight
    for step in range(4):
        fn = EventWarping(c,device)
        terms = []
        opt.zero_grad()
        for _ in range(10):
            b = next(batches)
            out = model(model_input(b,m,device), b["event_cnt"].to(device))
            fn.event_flow_association(out['flow'],b['event_list'].to(device),
                b['event_list_pol_mask'].to(device),b['event_mask'].to(device))
            terms.append(depth_tv(out['relative_inverse_depth']))
        base = fn()
        tv = window_tv(terms)
        assert fn.num_events == 10000 and torch.isfinite(base) and torch.isfinite(tv)
        g0, = torch.autograd.grad(base,head,retain_graph=True)
        g1, = torch.autograd.grad(tv,head,retain_graph=True)
        assert torch.isfinite(g0).all() and torch.isfinite(g1).all()
        print(name[:6], step+1, 'base',float(base.detach()/8),'tv',float(tv.detach()/8),
              'grad_base',float(g0.norm()),'grad_tv',float(g1.norm()),
              'ratio',float(weight*g1.norm()/g0.norm().clamp_min(1e-12)),flush=True)
        if warm:
            assert g0.norm()>0 and g1.norm()>0
        else:
            if step==0:
                assert tv.item()==0 and g1.norm()==0
            if step>=2:
                assert tv>0 and g1.norm()>0
            (base+weight*tv).backward()
            torch.testing.assert_close(head.grad,g0+weight*g1,rtol=1e-3,atol=1e-5)
            torch.nn.utils.clip_grad_norm_(model.parameters(),100,error_if_nonfinite=True)
            opt.step()
    if not warm:
        val = mv(c)
        restored = EVFlowNet(val['model'].copy()).to(device).eval()
        restored.load_state_dict(model.state_dict(),strict=True)
        loader = H5Loader(val,m['num_bins'])
        with torch.inference_mode():
            b = loader.custom_collate([loader[0]])
            pred = restored(model_input(b,m,device), b['event_cnt'].to(device))
            rho = pred['relative_inverse_depth']
            assert rho.shape==(1,1,256,256) and torch.isfinite(rho).all() and rho.min()>0
            assert torch.isfinite(pred['flow'][-1]).all() and torch.allclose(rho.mean(),rho.new_tensor(1.))
            print('MVSEC_OK',name,float(rho.std()))


if __name__=='__main__':
    import sys
    warm = '--calibrate' in sys.argv
    for name in Path('separate2.txt' if warm else 'tv2.txt').read_text().splitlines():
        w = 1. if warm else YAMLParser('configs/exp/'+name+'.yml').config['loss']['depth_tv_weight']
        probe(name,w,warm)
    print('CALIBRATED' if warm else 'S13_OK')
