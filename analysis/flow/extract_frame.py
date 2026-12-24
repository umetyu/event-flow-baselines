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
dev=torch.device("cpu")
tags = ['s5b_evflownet-voxel5_w1000_seed0','s6_evflownet-tsv20_w1000_seed0','s6_evflownet-tsvm_w1000_seed0']
keys=['voxel','ts20','multi']
ids=['bb57fd8f96c04b38a2aedb7875a026f2','049032ba6a374a439e6d959c2518a91e','deacf56e23754a4a9ef05c2859239c79']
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
idx=int(np.argmin(abs(stamps-31.532594919204712)))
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
sample=loader[0]
xs,ys,ts,ps=loader.get_events(file,i0,i1)
xs,ys,_,ps=loader.event_formatting(xs,ys,ts,ps)
assert len(ts)==sample['event_list'].shape[-1]
mask=sample['event_mask'][0].bool()
gt=sample['gtflow'].float()
valid=mask & gt.isfinite().all(0) & (gt.norm(dim=0)>0)
scale=128*float(sample['dt_gt'])/float(sample['dt_input'])
out=dict(interval=stamps[idx:idx+2],idx=idx,events=sample['event_cnt'].numpy(),gt=gt.numpy(),valid=valid.numpy(),n_events=len(ts),runs=ids)
note('n',len(ts),'valid',int(valid.sum()),'dt',sample['dt_gt'],sample['dt_input'],'gt at (42,53)',gt[:,53,42])
for j,(tag,key,rid,cfg) in enumerate(zip(tags,keys,ids,cfgs)):
 root=Q if j==0 else R/'runs'/tag
 path=next((root/'mlruns').glob('*/'+rid+'/artifacts/model/data/model.pth'))
 with redirect_stdout(sys.stderr):
  model=EVFlowNet(cfg['model'].copy())
  sd=torch.load(path,map_location='cpu',weights_only=True)
  model.load_state_dict(sd,strict=True)
  model.eval()
  if j:
   from dataloader.base import BaseDataLoader
   tsloader=BaseDataLoader(cfg,cfg["model"]["num_bins"])
   sample['event_voxel']=tsloader.create_ts_encoding(xs,ys,ts,ps,0)*mask
  b=loader.custom_collate([sample])
  with torch.no_grad():
   inp=model_input(b,cfg['model'],dev)
   est=model(inp,b['event_cnt'])['flow'][-1][0]*scale
  assert est.isfinite().all()
  out[key]=est.numpy()
  note(key,inp.shape,"error",float((gt-est).norm(dim=0)[valid].mean()),'at (42,53)',est[:,53,42])
buf=io.BytesIO()
np.savez_compressed(buf,**out)
sys.stdout.buffer.write(buf.getvalue())
