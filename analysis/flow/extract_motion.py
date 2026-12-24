"""Regenerate an aligned qualitative example from saved lowest-training-loss checkpoints."""
from pathlib import Path
import os, yaml, torch, h5py, numpy as np, sys, copy, io
from configs.parser import YAMLParser
from models.model import EVFlowNet
from dataloader.h5 import H5Loader
from utils.utils import model_input
from dataloader.encodings import events_to_voxel
from contextlib import redirect_stdout
R,Q=map(Path,(os.environ['R'],os.environ['Q']))
def note(*a):print(*a,file=sys.stderr,flush=True)
dev=torch.device("cuda" if os.environ.get("SLURM_JOB_ID") and torch.cuda.is_available() else "cpu")
V=Path(os.environ['V'])
tags=[s+'_w1000_seed0' for s in ['s5b_evflownet-voxel5','s7_evflownet-voxel5-aff1','s6_evflownet-tsv5','s7_evflownet-tsv5-aff1']]
keys=['voxel','voxel_aff','ts5','ts5_aff']
ids=['bb57fd8f96c04b38a2aedb7875a026f2','c4a0df4dad8643748bfbe01aebf0a448','4a0618efd657479d988dadf5aec145c1','4ddf6d0846124726a2be7615cfad872d']
cfgs=[]
for tag in tags:
 cfg=YAMLParser('configs/exp/'+tag+'.yml').config
 with open('configs/exp/eval_mvsec_dt1.yml') as f:
  for k,val in yaml.safe_load(f).items():cfg.setdefault(k,{}).update(val)
 cfg['data']['path']=YAMLParser.expand(cfg['data']['path'])
 cfgs.append(cfg)
loader=H5Loader(cfgs[0],5)
file=loader.open_files[0]
assert Path(file.filename).name=='indoor_flying1_data.h5'
stamps=np.array(loader.open_files_flowmaps[0].ts)-file.attrs['t0']
idx=int(os.getenv("FIRST","988"))
note("selected interval",idx,stamps[idx:idx+2])
loader.batch_row[0]=idx
i0,i1=loader.get_event_index(0,window=1)
# Reconstruct the hot-pixel counts up to the selected timestamp.
from dataloader.encodings import binary_search_array
t0=file.attrs['t0']
prevts=file['events/ts'][:i0+1]
bounds=[binary_search_array(prevts,t0+t) for t in stamps[:idx+1]]
bounds[-1]=i0
xy=file["events/ys"][:i0].astype(np.int64)*256+file["events/xs"][:i0]
hits=np.zeros(256*256,dtype=np.float32)
for start,end in zip(bounds,bounds[1:]):
 if end-start>10: hits[np.unique(xy[start:end])]+=1
loader.hot_idx[0]=idx
loader.hot_events[0]=torch.from_numpy(hits.reshape(256,256))
models=[]
from dataloader.base import BaseDataLoader
tsloader=BaseDataLoader(cfgs[2],2)
for j,(tag,key,rid,cfg) in enumerate(zip(tags,keys,ids,cfgs)):
 root=[Q,V,R/'runs'/tag,R/'retry-cuda'/'fresh'/tag][j]
 path=next((root/'mlruns').glob('*/'+rid+'/artifacts/model/data/model.pth'))
 with redirect_stdout(sys.stderr):
  model=EVFlowNet(cfg['model'].copy())
  sd=torch.load(path,map_location='cpu',weights_only=True)
  model.load_state_dict(sd,strict=True)
  models.append(model.eval().to(dev))
record=[]
for num in range(idx,idx+int(os.getenv('COUNT','1'))):
 assert loader.batch_row[0]==num
 i0,i1=loader.get_event_index(0,window=1)
 sample=loader[0]
 xs,ys,ts,ps=loader.get_events(file,i0,i1)
 xs,ys,_,ps=loader.event_formatting(xs,ys,ts,ps)
 assert len(ts)==sample['event_list'].shape[-1]
 mask=sample['event_mask'][0].bool()
 gt=sample['gtflow'].float()
 valid=mask & gt.isfinite().all(0) & (gt.norm(dim=0)>0)
 scale=128*float(sample['dt_gt'])/float(sample['dt_input'])
 out=dict(interval=stamps[num:num+2],idx=num,events=sample['event_cnt'].numpy(),gt=gt.numpy(),valid=valid.numpy(),n_events=len(ts),runs=ids)
 for j,(model,key,cfg) in enumerate(zip(models,keys,cfgs)):
  if j==2:sample['event_voxel']=tsloader.create_ts_encoding(xs,ys,ts,ps,0)*mask
  b=loader.custom_collate([sample])
  with torch.no_grad():
   inp=model_input(b,cfg['model'],dev)
   if j%2:assert torch.equal(inp,prev)
   prev=inp.clone()
   est=model(inp,b['event_cnt'].to(dev))['flow'][-1][0].cpu()*scale
  assert est.isfinite().all()
  out[key]=est.numpy()
 note(num,int(valid.sum()),[float(np.linalg.norm(out[k]-out['gt'],axis=0)[out['valid']].mean()) for k in keys])
 if os.environ.get('COUNT'):
  yy,xx=np.where(out['valid'])
  record.append(dict(idx=num,interval=out['interval'],xy=np.column_stack([xx,yy]).astype('uint8'),vel=np.stack([out[k][:,yy,xx] for k in ['gt']+keys]).astype('float16')))
 else:
  buf=io.BytesIO()
  np.savez_compressed(buf,**out)
  sys.stdout.buffer.write(buf.getvalue())
if record:np.savez_compressed(os.environ['SLURM_SUBMIT_DIR']+'/clip.npz',**{str(t['idx'])+'_'+k:v for t in record for k,v in t.items()})

