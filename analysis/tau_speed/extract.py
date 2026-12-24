"""Run in the Miconi variant repo root with EVFLOW_DATA set. Outputs a CSV to stdout."""
from pathlib import Path
import sys,csv
weights=(0.6471140384674072, 0.4054846465587616, 0.5280503630638123)
alpha=(-0.3231726288795471, -1.3535354137420654, -1.3815038204193115)
eta_logit=(-1.272477626800537,)
name="s9_evflownet-tsvm-differentiable-hebbian_w1000_seed0"
import torch,numpy as np,yaml
from configs.parser import YAMLParser
from dataloader.h5 import H5Loader
from models.trace_fusion import TraceFusion
from utils.utils import model_input

cfg=YAMLParser('configs/exp/'+name+'.yml').config
with open('configs/exp/eval_mvsec_dt1.yml') as f:
 for k,val in yaml.safe_load(f).items():cfg.setdefault(k,{}).update(val)
cfg["data"]["path"]=YAMLParser.expand(cfg["data"]["path"])
cfg['loader']['batch_size']=4
data=H5Loader(cfg,6)
model=TraceFusion(3,True).eval()
model.load_state_dict({'w':torch.tensor(weights).view(3,1,1),'alpha':torch.tensor(alpha).view(3,1,1),'eta_logit':torch.tensor(eta_logit[0])})
eta=model.eta_logit.sigmoid()

def rank(x):
 order=np.argsort(x,kind="stable")
 s=x[order]
 cuts=np.flatnonzero(np.r_[True,s[1:]!=s[:-1],True])
 r=np.empty(len(x))
 r[order]=np.repeat((cuts[:-1]+cuts[1:]-1)/2,np.diff(cuts))
 return r
def corr(x,y):
 x=x-x.mean()
 y=y-y.mean(axis=0)
 return x@y/np.maximum(np.linalg.norm(x)*np.linalg.norm(y,axis=0),1.e-18)
def share(v):
 a=v.mean(0)
 return a/a.sum()
keys="share raw weight_abs contribution within_rho within_pearson within_raw_rho low high".split()
out=csv.writer(sys.stdout,lineterminator="\n")
out.writerow(['sequence','idx','dt_s','events','valid_pixels','speed_px_s','median_px_s','low_px_s','high_px_s']+[f'{key}_{t}' for key in keys for t in (5,20,80)])
with torch.no_grad():
 for k,path in enumerate(data.files):
  seq=Path(path).name.split('_data')[0]
  print('starting',seq,file=sys.stderr,flush=True)
  for idx in np.linspace(1,data.get_iters(k)-3,100,dtype=int):
   data.batch_row[k]=int(idx)
   b=data.custom_collate([data[k]])
   dt=float(b['dt_gt'].item())
   if dt<=0 or b['dt_input'].item()<=0:continue
   frames=model_input(b,cfg['model'],'cpu')
   gt=b['gtflow'][0].double().norm(dim=0)/dt
   valid=(gt>0)&torch.isfinite(gt)&b['event_mask'][0,0].bool()
   if valid.sum()<20:continue
   speed=gt[valid].numpy()
   fs=frames[0,:,:,valid].reshape(4,2,3,-1)
   h=0
   for j,x in enumerate(fs):
    w=model.w.view(1,3,1)+model.alpha.view(1,3,1)*h
    y=torch.tanh((x*w).sum(1))
    if j<3:h=(1-eta)*h+eta*x*y.unsqueeze(1)
   torch.testing.assert_close(y,model(frames)[0,:,valid])
   act=x.sum(1,keepdim=True)>0
   assert act.any(0).all()
   # Pool absolute weights over the active polarities at each pixel.
   def arr(v):
    return v.sum(0).T.double().numpy()
   mag=arr(w.abs()*act)
   raw=arr(w*act)/arr(act.float())
   contrib=arr((w*x).abs())
   relative=mag/mag.sum(1,keepdims=True)
   rs=rank(speed)
   def rho(v):
    return corr(rs,np.stack([rank(t) for t in v.T],axis=1))
   lo=speed<=np.quantile(speed,.2)
   hi=speed>=np.quantile(speed,.8)
   stats=[share(mag),raw.mean(0),(mag/arr(act.float())).mean(0),share(contrib),rho(relative),corr(speed,relative),rho(raw),share(mag[lo]),share(mag[hi])]
   out.writerow([seq,idx,dt,b['event_list'].shape[1],len(speed),speed.mean(),np.median(speed),speed[lo].mean(),speed[hi].mean(),*np.concatenate(stats)])
  print('done',seq,file=sys.stderr,flush=True)

