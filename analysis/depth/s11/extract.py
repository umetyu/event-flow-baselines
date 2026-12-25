import numpy as np, torch, os, h5py, time
from pathlib import Path
from configs.parser import YAMLParser
from models.model import EVFlowNet
from dataloader.h5 import H5Loader,Frames
from dataloader.encodings import binary_search_array,events_to_voxel
from utils.utils import model_input
from train_flow import build_validation_sets
root=Path(os.getenv('DEPTHGN_ROOT', Path.cwd().parent))
dest=Path(os.getenv('DEPTH_OUTPUT', Path(__file__).parent))
names={int(n.split('_')[1])-1:n for n in Path(os.getenv('DEPTH_MANIFEST','depth2.txt')).read_text().splitlines()}
ids=[6,10]
frames=[450,700,950,977,1000,1030,1061,1300,1550,1800]
def cfg(i):
 c=YAMLParser('configs/exp/'+names[i-1]+'.yml').config
 return next(val for k,_,val in build_validation_sets(c) if k=='aee_mvsec_dt1')
device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(2)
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
out={k:np.stack([s[0][k] for s in samples]) for k in samples[0][0]}
out['ids']=np.array(ids)
for i in ids:
 c=cfg(i)
 path=next((root/'runs'/names[i-1]).glob('mlruns/*/*/artifacts/checkpoints/last_state.pth'))
 st=torch.load(path,map_location='cpu',weights_only=False)
 epoch=int(st['epoch'])+1
 m=EVFlowNet(c['model'].copy())
 m.load_state_dict(st['model'],strict=True)
 del st
 m.to(device).eval()
 maps=[];flows=[]; errors=[]
 with torch.inference_mode():
  for sample,stack,voxel,cnt in samples:
   if i==13:x=voxel
   elif i in (10,12):x=stack
   elif i==8:x=stack[:,-1]
   else:
    j=i//2-1
    x=stack[:,-1,[j,j+3]]
   pred=m(x.to(device),cnt.to(device))
   rho=pred['relative_inverse_depth'][0,0].cpu().numpy()
   assert rho.shape==(256,256) and np.isfinite(rho).all() and rho.min()>0 and abs(float(rho.mean())-1)<1e-4
   maps.append(rho)
   flow=pred['flow'][-1][0].cpu().numpy()*sample['scale']
   flows.append(flow)
   errors.append(np.linalg.norm(flow-sample['gt'],axis=0)[sample['valid']].mean())
 out[f'rho{i}']=np.stack(maps)
 out[f'flow{i}']=np.stack(flows)
 out[f'epoch{i}']=epoch
 out[f'aee{i}']=np.array(errors)
 print('ID',i,'epoch',epoch,'p1/50/99',np.percentile(maps,[1,50,99]))
 del m
np.savez_compressed(dest/'depth.npz',**out)
print('DONE')
