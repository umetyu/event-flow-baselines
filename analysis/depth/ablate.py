import numpy as np, torch, os, h5py, time
from pathlib import Path
from configs.parser import YAMLParser
from models.model import EVFlowNet
from dataloader.h5 import H5Loader,Frames
from dataloader.encodings import binary_search_array,events_to_voxel
from utils.utils import model_input
from train_flow import build_validation_sets
root=Path(os.environ.get('ACC13_ROOT',Path.cwd().parent))
dest=Path(__file__).parent
names=Path('acc13.txt').read_text().splitlines()
ids=[13,2,4,6,8,10,12]
frames=[450,700,950,977,1000,1030,1061,1300,1550,1800]
def cfg(i):
 c=YAMLParser('configs/exp/'+names[i-1]+'.yml').config
 return next(val for k,_,val in build_validation_sets(c) if k=='aee_mvsec_dt1')
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(3)
print('device',device)
loader=H5Loader(cfg(10),6)
file=loader.open_files[0]
assert Path(file.filename).name=='indoor_flying1_data.h5'
t0=file.attrs['t0']
stamps=np.array(loader.open_files_flowmaps[0].ts)
aps=Frames()
file['images'].visititems(aps)
print('images',len(aps.ts),aps.ts[0],stamps[0])
samples=[]
# Reproduce hot pixel history on the same dt1 grid.
loader.batch_row[0]=max(frames)
upto=loader.get_event_index(0,window=1)[1]
times=file['events/ts'][:]
bounds=[binary_search_array(times,t) for t in stamps[:max(frames)+2]]
xy=file['events/ys'][:upto].astype(np.int32)*256+file['events/xs'][:upto]
hits=np.zeros(65536,np.float32)
for i,(start,end) in enumerate(zip(bounds,bounds[1:])):
 if i in frames:
  loader.hot_idx[0]=i
  loader.hot_events[0]=torch.from_numpy(hits.copy().reshape(256,256))
  loader.batch_row[0]=i
  s=loader[0]
  mask=s['event_mask'][0].bool()
  loader.batch_row[0]=i
  a0,a1=loader.get_event_index(0,window=1)
  raw=loader.get_events(file,a0,a1)
  xs,ys,t,p=loader.event_formatting(*raw)
  assert len(t)==s['event_list'].shape[-1] and len(t)>10, (i,len(t),s['event_list'].shape, a0, a1,start,end)
  vox=events_to_voxel(xs,ys,t,p,5,sensor_size=(256,256))*mask
  b=loader.custom_collate([s])
  full=model_input(b,cfg(10)['model'],torch.device('cpu'))
  k=int(np.argmin(abs(np.array(aps.ts)-stamps[i])))
  image=np.array(file['images'][aps.names[k]]).squeeze()
  gt=s['gtflow'].float()
  valid=mask & gt.isfinite().all(0) & (gt.norm(dim=0)>0)
  sample=dict(idx=i,t=stamps[i]-t0,end=stamps[i+1]-t0,aps_t=aps.ts[k]-t0,
              image=image,counts=s['event_cnt'].numpy(),gt=gt.numpy(),valid=valid.numpy(),
              scale=128*float(s['dt_gt'])/float(s['dt_input']))
  samples.append((sample,full,vox[None],b['event_cnt']))
  print('dt1',i,sample['t'],sample['aps_t'],image.shape,int(valid.sum()))
 if end-start>10:hits[np.unique(xy[start:end])]+=1
assert len(samples)==len(frames)
import json,csv
from torch.nn import functional as F
trcfg=YAMLParser('configs/exp/'+names[9]+'.yml').config
trcfg['loader']['batch_size']=1
trcfg['loader']['augment']=[]
tr=H5Loader(trcfg,6)
train=[]
for k in range(16):
 q=tr.custom_collate([tr[0]])
 train.append(({},model_input(q,trcfg['model'],torch.device('cpu')),None,q['event_cnt']))
def inp(i,ss):
 x=torch.cat([s[1] for s in ss])
 if i not in (10,12):
  j=i//2-1
  x=x[:,-1,[j,j+3]]
 return x.to(device),torch.cat([s[3] for s in ss]).to(device)
def stats(a):
 a=a.detach().float()
 return [round(float(v),8) for v in (a.min(),a.mean(),a.max(),a.flatten(1).std(1).mean(),(a>0).float().mean())]
res=[]
with torch.no_grad():
 for i in (6,10,4,12):
  c=cfg(i)
  path=next((root/'runs'/names[i-1]).glob('mlruns/*/*/artifacts/checkpoints'))
  m=EVFlowNet(c['model'].copy())
  st=torch.load(path/'last_state.pth',map_location='cpu',weights_only=False)
  epoch=int(st['epoch'])+1
  m.load_state_dict(st['model'],strict=True)
  del st
  m.to(device).eval()
  u=m.multires_unet
  ins=[]
  def fetch(mod,x):
   ins.append(x[0].detach())
  for d in u.decoders:d.register_forward_pre_hook(fetch)
  for ds,ss in [('IF1',samples),('train',train)]:
   ins.clear()
   x,cnt=inp(i,ss)
   y=m(x,cnt)
   for k in (1,2,3):
    z=ins[k]
    n=(z.shape[1]-1)//2
    assert z.shape[1]==2*n+1
    d=u.decoders[k];p=u.preds[k]
    for mode in ('original','zero_prev_logit','zero_prev_features','encoder_only','prev_logit_only'):
     q=z.clone()
     if mode in ('zero_prev_logit','encoder_only'):q[:,0]=0
     if mode in ('zero_prev_features','encoder_only','prev_logit_only'):q[:,1:n+1]=0
     if mode=='prev_logit_only':q[:,n+1:]=0
     a=p(d(q))
     b=F.softplus(a)+1e-4
     r=b/b.mean((2,3),keepdim=True)
     if mode=='original' and k==3:assert torch.allclose(y['relative_inverse_depth'],r)
     row=dict(id=i,epoch=epoch,dataset=ds,size=a.size(-1),mode=mode,z_mean=float(a.mean()),z_max=float(a.max()),spatial_sd=float(r.flatten(1).std(1).mean()))
     res.append(row)
     if ds=='IF1' and k==3:print(row)
  del m,u
with open(dest/'ablate.csv','w') as f:
 w=csv.DictWriter(f,fieldnames=list(res[0]))
 w.writeheader()
 w.writerows(res)
print('DONE')
