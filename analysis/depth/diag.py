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
report=[]
for i in (6,10,4,12):
 c=cfg(i)
 path=next((root/'runs'/names[i-1]).glob('mlruns/*/*/artifacts/checkpoints'))
 history=list(csv.DictReader(open(root/'metrics'/(names[i-1]+'.csv'))))
 best=1+int(min(history,key=lambda o:float(o['val_loss_od2']))['epoch'])
 for tag in ['last','best','init'] if i in (6,10) else ['last']:
  m=EVFlowNet(c['model'].copy())
  epoch=0
  if tag!='init':
   st=torch.load(path/('last_state.pth' if tag=='last' else 'val_od2_best.pth'),map_location='cpu',weights_only=False)
   epoch=int(st['epoch'])+1 if tag=='last' else best
   m.load_state_dict(st['model'] if tag=='last' else st,strict=True)
   del st
  m.to(device).eval()
  u=m.multires_unet
  v={}
  def hook(k):
   def f(mod,x,y): v[k]=y
   return f
  for k,d in enumerate(u.decoders):
   d.conv2d.register_forward_hook(hook('pre'+str(k)))
   d.register_forward_hook(hook('dec'+str(k)))
  u.encoders[0].register_forward_pre_hook(lambda mod,inp:v.update(front=inp[0]))
  m.affine.register_forward_pre_hook(lambda mod,inp:v.update(logit=inp[1]))
  m.affine.register_forward_hook(hook('aff'))
  for ds,ss in [('IF1',samples),('train',train)]:
   x,cnt=inp(i,ss)
   v.clear()
   with torch.no_grad():
    y=m(x,cnt)
    r=y['relative_inverse_depth']
    res=dict(id=i,tag=tag,epoch=epoch,data=ds,input=stats(x),front=stats(v['front']),flow=stats(y['flow'][-1]),params=stats(v['aff'][2]),layers=[])
    for k,l in enumerate(v['logit']):
     pre,dec=v['pre'+str(k)],v['dec'+str(k)]
     res['layers'].append(dict(pre=stats(pre),dec=stats(dec),logit=stats(l),positive=stats(F.softplus(l)),rho=stats(v['aff'][1][k]),sigmoid=stats(l.sigmoid()),bias=float(u.preds[k].conv2d.bias[0])))
    print(i,tag,epoch,ds,'front',res['front'][3],'SD',[s['rho'][3] for s in res['layers']],'preMax',res['layers'][-1]['pre'][2],'logit',stats(l),'sp',stats(F.softplus(l))[:3])
   if tag!='init':
    with torch.enable_grad():
     m.zero_grad(set_to_none=True)
     y=m(x[:1],cnt[:1])
     rho=y['relative_inverse_depth']
     l=v['logit'][-1]
     pre=v['pre'+str(len(v['logit'])-1)]
     l.retain_grad();pre.retain_grad()
     torch.manual_seed(10)
     (rho*torch.randn_like(rho)).sum().backward()
     res['grad_max']={k:float(a.grad.abs().max()) for k,a in [('logits',l),('pre',pre),('pred_weight',u.preds[-1].conv2d.weight),('dec_weight',u.decoders[-1].conv2d.weight)]}
   report.append(res)
   (dest/'diag.json').write_text(json.dumps(report,indent=2))
  v.clear()
  del m,u
print('DONE')
