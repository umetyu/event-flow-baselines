from pathlib import Path
import csv,numpy as np,sys
from scipy.stats import spearmanr
out=Path(sys.argv[1])
z=np.load('depth.npz')
a=np.load('if1_gt10.npz')
assert np.array_equal(a['frame_id'],z['idx'])
assert np.allclose(a['aps_ts']-a['t0'],z['t'],atol=1.e-6,rtol=0)
offset=(a['gt_ts']-a['aps_ts'])*1000
Z=a['depth_m'].astype(float)
valid=(Z>0)&np.isfinite(Z)
cnt=z['counts'].sum(axis=1)
models=dict(zip(z['ids'],['Voxel grid','Fixed 5 ms','Fixed 20 ms','Fixed 80 ms','Stacked multi-τ','Miconi','Spatial Hebbian']))
t=z['t']
def rel(v,mask):
 r=np.full(v.shape,np.nan)
 r[mask]=v[mask]/np.mean(v[mask])
 return r
GT=np.full(Z.shape,np.nan)
pred={i:np.full(Z.shape,np.nan) for i in models}
rows=[]
for j in range(len(t)):
 for region,m in [('valid',valid[j]),('event',valid[j]&(cnt[j]>0))]:
  g=rel(np.divide(1,Z[j],where=m,out=np.zeros_like(Z[j])),m)
  if region=='valid':GT[j]=g
  for i,model in models.items():
   p=rel(z[f'rho{i}'][j].astype(float),m)
   if region=='valid':pred[i][j]=p
   corr=float(spearmanr(p[m],g[m]).statistic) if np.ptp(p[m])>1e-12 else None
   mae=np.abs(g[m]-p[m]).mean()
   baseline=np.abs(g[m]-1).mean()
   rows.append(dict(frame=int(z['idx'][j]),time_s=t[j],gt_index=a['gt_index'][j],gt_minus_aps_ms=offset[j],region=region,n_px=m.sum(),model=model,epoch=int(z[f'epoch{i}']),spearman=corr,relative_inverse_depth_mae=mae,uniform_mae=baseline))
def dump(fn,data):
 with open(out/f'Acc13-GT-{fn}.csv','w',encoding='utf-8-sig',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
dump('frames',rows)
summary=[]
for region in ('valid','event'):
 for i,model in models.items():
  sub=[row for row in rows if row['region']==region and row['model']==model]
  co=[v['spearman'] for v in sub if v['spearman']!=None]
  err=np.array([v['relative_inverse_depth_mae'] for v in sub])
  flat=np.array([v['uniform_mae'] for v in sub])
  summary.append(dict(region=region,model=model,epoch=int(z[f'epoch{i}']),frames=len(sub),mean_spearman=np.mean(co) if co else None,mean_mae=err.mean(),mean_uniform_mae=flat.mean(),improvement_vs_uniform_pct=100*(1-err.mean()/flat.mean()),frames_better_than_uniform=int((err<flat-1e-10).sum())))
  print(region,model,round(np.mean(co),3) if co else '-',round(err.mean(),4),round(flat.mean(),4),np.round(co,2) if region=='valid' else '')
dump('summary',summary)
