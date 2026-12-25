"""Exercise the production training loss, optimizer, telemetry and validation path."""
import copy
import csv
from pathlib import Path
import tempfile
import torch
from check13 import EVFlowNet, H5Loader, EventWarping, model_input, config, YAMLParser, device, mv
from models.depth_meter import DepthMeter

def test(name, idx, separate=False):
    c = YAMLParser("configs/exp/" + name + ".yml").config
    if separate:
        baseline = name.replace("s12_", "s11_").replace("-separate_", "-gn0_")
        old = YAMLParser("configs/exp/" + baseline + ".yml").config
    else:
        old = config(idx-1)
    original = copy.deepcopy(c)
    if separate:
        assert original["model"].pop("depth_composition") == "separate_translation"
    else:
        assert original["model"].pop("depth_gn_zero") is True
    original["experiment"] = old["experiment"]
    assert original == old
    m = c["model"]
    torch.manual_seed(0)
    base = EVFlowNet(old['model'].copy())
    torch.manual_seed(0)
    net = EVFlowNet(m.copy())
    assert sum(p.numel() for p in net.parameters()) == sum(p.numel() for p in base.parameters()) + (1539 if separate else 0)
    for k,w in net.state_dict().items():
        if '.preds.' in k or k.startswith('affine.translation.'):
            assert not torch.count_nonzero(w)
        else:
            assert torch.equal(w,base.state_dict()[k]), k
    assert len(net.multires_unet.preds)==4
    for norm,head in net.multires_unet.preds:
        assert norm.num_groups==1 and not norm.affine and head.conv2d.kernel_size==(1,1)
    net.to(device).train()
    meter=DepthMeter()
    opt=torch.optim.Adam(net.parameters(),lr=c['optimizer']['lr'])
    dataset=H5Loader(c,m['num_bins'])
    batches=iter(torch.utils.data.DataLoader(dataset,batch_size=8,collate_fn=dataset.custom_collate))
    for step in range(4):
        fn=EventWarping(c,device)
        for _ in range(10):
            b=next(batches)
            out=net(model_input(b,m,device), b["event_cnt"].to(device))
            fn.event_flow_association(out['flow'],b['event_list'].to(device),
                b['event_list_pol_mask'].to(device),b['event_mask'].to(device))
        assert fn.num_events==10000
        loss=fn()
        assert torch.isfinite(loss)
        loss.backward()
        meter.observe(net)
        gradients=[float(h[1].conv2d.weight.grad.norm()) for h in net.multires_unet.preds]
        spread=[float(v.flatten(1).std(1).mean()) for v in net.depth_maps]
        print(name,step+1,"loss",float(loss),"gradient",gradients,"std",spread,flush=True)
        if step==0:
            assert all(torch.allclose(r,torch.ones_like(r)) for r in net.depth_maps)
            assert net.affine.fc.weight.grad.norm()>0 and not any(gradients)
            if separate:
                assert net.affine.translation.weight.grad.norm()>0
        if step==1: assert min(gradients)>0
        if step>=2: assert min(spread)>0 and net.multires_unet.decoders[-1].conv2d.weight.grad.norm()>0
        if step==3 and idx==10:
            assert net.hebbian.alpha.grad.norm()>0 and net.hebbian.eta_logit.grad.norm()>0
        torch.nn.utils.clip_grad_norm_(net.parameters(),100,error_if_nonfinite=True)
        opt.step()
        opt.zero_grad()
    with tempfile.TemporaryDirectory() as tmp:
        meter.flush(tmp,name,1)
        with open(Path(tmp)/(name+'.depth.csv')) as stream:
            assert len(list(csv.DictReader(stream)))==4
    val=mv(c)
    restored=EVFlowNet(val['model'].copy()).to(device).eval()
    restored.load_state_dict(net.state_dict(),strict=True)
    loader=H5Loader(val,m['num_bins'])
    with torch.inference_mode():
        b=loader.custom_collate([loader[0]])
        pred=restored(model_input(b,m,device), b['event_cnt'].to(device))
        rho=pred['relative_inverse_depth']
        assert rho.shape==(1,1,256,256) and torch.isfinite(rho).all() and rho.min()>0
        assert torch.isfinite(pred['flow'][-1]).all() and torch.allclose(rho.mean(),rho.new_tensor(1.))
        print('MVSEC_OK',name,float(rho.std()),flush=True)

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--separate', action='store_true')
    separate = parser.parse_args().separate
    names=Path('separate2.txt' if separate else 'depth2.txt').read_text().splitlines()
    assert len(names)==2
    for name,idx in zip(names,[6,10]):
        test(name,idx,separate)
    print('S12_OK' if separate else 'DEPTH2_OK')
