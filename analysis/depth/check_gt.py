from pathlib import Path
import h5py, numpy as np, sys
gt_dir=Path(sys.argv[1])
z=np.load('depth.npz')
with h5py.File(Path(sys.argv[2]),'r') as f:
 t0=f.attrs['t0']
 ts=t0+z['t']
for fn in sorted(gt_dir.glob('*_gt.hdf5')):
 with h5py.File(fn,'r') as f:
  l=f['davis/left']
  if 'indoor_flying1' in fn.name:print('keys',list(l))
  d=l['depth_image_raw']
  t=l['depth_image_raw_ts'][:].reshape(-1)
  assert d.shape==(len(t),260,346) and np.all(np.diff(t)>=0)
  print(fn.name,fn.stat().st_size,d.shape,d.dtype,t[0],t[-1],np.nanmax(d[len(t)//2]),np.nanmax(d[-1]))
  if 'indoor_flying1' not in fn.name: continue
  idx=np.array([np.argmin(abs(t-tt)) for tt in ts])
  depth=np.array([d[j,2:258,45:301] for j in idx])
  ok=(depth>0)&np.isfinite(depth)
  print('GT offsets and coverage')
  for j,k in enumerate(idx): print(j,k,round(1e3*(t[k]-ts[j]),3),round(ok[j].mean(),3),np.round(np.percentile(depth[j][ok[j]],[0,5,50,95,100]),2))
  np.savez_compressed('if1_gt10.npz',depth_m=depth,gt_ts=t[idx],gt_index=idx,aps_ts=ts,frame_id=z['idx'],t0=t0)
