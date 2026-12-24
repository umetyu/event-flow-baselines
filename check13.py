import json, gc, copy
from pathlib import Path
import torch,numpy as np
from models.model import EVFlowNet,relative_depth_flow
from models.trace_fusion import SpatialFusion,TraceFusion
from train_flow import build_validation_sets
from configs.parser import YAMLParser
from dataloader.h5 import H5Loader,sum_surfaces
from utils.utils import model_input
from loss.flow import EventWarping

device=torch.device('cuda')
names=Path('acc13.txt').read_text().splitlines()
assert len(set(names))==13
def config(i): return YAMLParser('configs/exp/'+names[i]+'.yml').config
def mv(c):return next(v for k,_,v in build_validation_sets(c) if k=='aee_mvsec_dt1')
def check():
    ones=torch.ones(4)
    t=np.array([0.,.005,.010,.015])
    x=sum_surfaces(ones,ones,t,torch.tensor([1.,1.,-1.,1.]),(4,4),np.array([.005,.020,.080]),4)
    for i,ref in enumerate(t):
        for k,tau in enumerate([.005,.020,.080]):
            for j in range(2):
                expected=sum(np.exp((s-ref)/tau) for idx,s in enumerate(t[:i+1]) if int(idx==2)==j)
                assert abs(x[i,j*3+k,1,1].item()-expected)<1e-5
    assert x[:,:,:,0].sum()==0
    p=torch.tensor([1.,2.,3.,4.,5.,6.]).view(1,1,2,3)
    logits=torch.zeros(1,1,5,5)
    field,r=relative_depth_flow(p,logits)
    assert torch.allclose(r,torch.ones_like(r))
    torch.testing.assert_close(field[0,:,0,0],torch.tensor([0.,-3.]))
    roll=torch.tensor([0.,-1.,0.,1.,0.,0.]).view_as(p)
    torch.testing.assert_close(relative_depth_flow(roll,logits)[0],relative_depth_flow(roll,torch.randn_like(logits))[0])
    assert not torch.allclose(field,relative_depth_flow(p,torch.randn_like(logits))[0])
    layer=SpatialFusion(3,4,True)
    s=torch.zeros(1,4,6,7,7)
    s[:,:,0,3,3]=1
    base=layer(s)
    shifted=s.clone()
    shifted[:,:,1,3,2]=1
    assert layer(shifted)[0,0,3,3]>base[0,0,3,3]
    assert layer(shifted)[0,1].abs().sum()==0
    torch.testing.assert_close(layer(s),base)
    print('unit checks OK',flush=True)
@torch.no_grad()
def saturation():
    c=config(8)
    meter=TraceFusion(3,plastic=True,steps=4).to(device)
    meter.monitor=True
    reports={}
    for tag,cfg in [('training',c),('mvsec',mv(c))]:
        if tag=='mvsec':cfg['loader']['batch_size']=4
        loader=H5Loader(cfg,6)
        bs=cfg['loader']['batch_size']
        for j in range(32):
            for b in range(bs):
                loader.batch_row[b]=int((j+.5)/32*max(1,loader.get_iters(b)-2))*cfg['data']['window']
            for b in range(bs):
                batch=loader.custom_collate([loader[b]])
                meter(model_input(batch,cfg['model'],device))
        n,l,h,bad=meter.take_counts()
        assert n>0 and bad==0
        reports[tag]={'windows':32*bs,'active':n,'n95':l,'n99':h,'pct95':100*l/n,'pct99':100*h/n}
        print('INIT_SAT',tag,reports[tag],flush=True)
    Path('../initial_saturation.json').write_text(json.dumps(reports,indent=2))
def run(i):
    c=config(i)
    m=c['model']
    depth=m.get('flow_head')=='affine_depth'
    assert depth==(i%2==1 or i==12) and c['loader']['n_epochs']==200
    assert i==12 or (m['ts_accumulate'] and not m['ts_memory'])
    model=EVFlowNet(m.copy()).to(device)
    opt=torch.optim.Adam(model.parameters(),lr=.0002)
    data=H5Loader(c,m['num_bins'])
    batches=iter(torch.utils.data.DataLoader(data,batch_size=8,collate_fn=data.custom_collate))
    if model.hebbian is not None:model.hebbian.monitor=True
    for step in range(3 if i==9 else 2):
        fn=EventWarping(c,device)
        for _ in range(10):
            b=next(batches)
            x=model_input(b,m,device)
            out=model(x,b['event_cnt'].to(device))
            if depth:
                r=out['relative_inverse_depth']
                r.retain_grad()
                assert torch.isfinite(r).all() and r.min()>0
            assert out['flow'][-1].shape==(8,2,128,128)
            fn.event_flow_association(out['flow'],b['event_list'].to(device),b['event_list_pol_mask'].to(device),b['event_mask'].to(device))
        assert fn.num_events==10000
        loss=fn()
        assert torch.isfinite(loss)
        loss.backward()
        if depth:
            assert model.affine.fc.weight.grad.abs().max()>0
            if step:assert r.grad.abs().max()>0, "no depth gradient"
        if i in (8,9):
            # The zero-initialized affine FC blocks all upstream gradients on
            # step zero. eta changes only once alpha is nonzero.
            lag=int(depth)
            g1=model.hebbian.alpha.grad.abs().max().item()
            g2=model.hebbian.eta_logit.grad.abs().max().item()
            print("plastic gradients",step,g1,g2,flush=True)
            assert np.isfinite(g1) and np.isfinite(g2)
            assert g1>0 if step>=lag else g1==0
            assert g2>0 if step>lag else g2==0
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),100.,error_if_nonfinite=True)
        assert norm>0
        opt.step()
        opt.zero_grad()
        print(names[i],step,float(loss),float(norm),flush=True)
    if model.hebbian is not None:print('TANH_TRAIN',names[i],model.hebbian.take_counts())
    model.eval()
    val=H5Loader(mv(c),m['num_bins'])
    with torch.no_grad():
        b=val.custom_collate([val[0]])
        x=model_input(b,m,device)
        flow=model(x,b['event_cnt'].to(device))['flow'][-1]
        assert torch.isfinite(flow).all() and flow.shape==(1,2,256,256)
    print('REAL_OK',names[i],flush=True)
if __name__=='__main__':
    check()
    if not Path('../initial_saturation.json').exists():
        saturation()
    else:
        print("Initial saturation from the same code",Path('../initial_saturation.json').read_text())
    for i in [8,9,10,11,12,0,1,2,3,4,5,6,7]:
        run(i)
        gc.collect()
    print('ACC13_OK')
