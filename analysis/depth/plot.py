from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import sys,csv
dest=Path(sys.argv[1])
z=np.load('depth.npz')
ids=list(z['ids'])
names=dict(zip(ids,['Voxel grid','Fixed τ = 5 ms','Fixed τ = 20 ms','Fixed τ = 80 ms','Stacked multi-τ','Miconi','Spatial Hebbian']))
epochs={i:int(z[f'epoch{i}']) for i in ids}
r={i:z[f'rho{i}'] for i in ids}
im=z['image']
cnt=z['counts'].sum(axis=1)
ts=z['t']
assert np.array_equal(ts,z['aps_t'])
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.linewidth':0.6})
ink='#112E48'; soft='#4A6276';line='#BCCBD3'
cmap=mpl.colors.LinearSegmentedColormap.from_list('depth',['#153B83','#397EC2','#94C9E7','#F5F5F1','#F9B891','#E76647','#A2222B'],N=513)
norm=mpl.colors.Normalize(.4,1.6,clip=True)
def frame(w,h):
 f=plt.figure(figsize=(w,h),facecolor='white')
 def label(x,y,s,fs=12,c=ink,b=False,ha='left'):
  f.text(x/w,1-y/h,s,va='center',ha=ha,color=c,fontsize=fs,weight='bold' if b else 'normal')
 def panel(x,y,a,i,j):
  ax=f.add_axes([x/w,1-(y+a)/h,a/w,a/h])
  if i=='im': ax.imshow(im[j],cmap='gray',vmin=0,vmax=255,interpolation='nearest')
  elif i=='ev':ax.imshow(np.log1p(cnt[j]),vmin=0,vmax=np.log(4),cmap='gray',interpolation='nearest')
  else:ax.imshow(r[i][j],norm=norm,cmap=cmap,interpolation='nearest')
  ax.set_xticks([]);ax.set_yticks([])
  for sp in ax.spines.values():sp.set_edgecolor(line)
 def scale():
  cy=h-.58
  bx=w*.265
  cax=f.add_axes([bx/w,1-(cy+.13)/h,1-2*bx/w,.13/h])
  bar=f.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal',ticks=[.4,.6,.8,1,1.2,1.4,1.6])
  bar.outline.set_visible(False);bar.ax.tick_params(labelsize=10.5,length=0,pad=5,colors=ink)
  bar.ax.set_xticklabels(['≤0.4','0.6','0.8','1.0','1.2','1.4','≥1.6'])
  label(bx-.24,cy+.065,'Lower  /  farther',11,'#245F9C',True,'right')
  label(w-bx+.24,cy+.065,'Higher  /  nearer',11,'#B73828',True)
 return f,label,panel,scale
def main(j):
 w=14;h=9.38
 f,label,panel,scale=frame(w,h)
 label(.32,.36,'Predicted relative inverse depth',21,ink,True)
 label(w-.32,.35,f'Indoor Flying 1    /    {ts[j]:.3f} s',14,ink,True,'right')
 label(.32,.77,'MVSEC   ·   Affine motion (K = 1) + depth   ·   Each map has mean 1.0. A uniform map gives no local depth correction.',11.6,soft)
 for k,i in enumerate(['im',13,8,10,2,4,6,12]):
  x=.32+(k%4)*3.39;y=1.43+(k//4)*3.76;a=3.19
  label(x,y-.2,'Camera' if i=='im' else names[i],12.8,ink,True)
  label(x+a,y-.2,'Reference' if i=='im' else 'Epoch '+str(epochs[i]),10.3,soft,False,'right')
  panel(x,y,a,i,j)
  if i!='im' and np.ptp(r[i][j])==0:
   label(x+a/2,y+a/2,'Uniform  ·  1.00',12,soft,False,'center')
 scale()
 return f
def overview():
 w=14;h=10.42
 f,label,panel,scale=frame(w,h)
 label(.32,.36,'Event activity and predicted relative inverse depth',20,ink,True)
 label(.32,.78,'MVSEC   ·   Indoor Flying 1   ·   Each row uses one shared event window. Bright event pixels indicate more activity.',11.6,soft)
 for k,i in enumerate(['im','ev',13,8,12]):
  x=.32+2.70*k;a=2.56
  name={'im':'Camera','ev':'Event count'}.get(i,names.get(i))
  label(x+a/2,1.21,name,12.8,ink,True,'center')
  label(x+a/2,1.5,{'im':'Window start','ev':'Both polarities'}.get(i,'Epoch '+str(epochs.get(i))),10.6,soft,False,'center')
  for l,j in enumerate([3,5,8]):
   y=1.72+2.71*l
   panel(x,y,a,i,j)
   if i=='im':
    f.text((x+.08)/w,1-(y+.08)/h,f'{ts[j]:.3f} s',va='top',ha='left',color='white',fontsize=11,bbox=dict(boxstyle='square,pad=0.25',fc=ink,ec='none',alpha=.9))
 scale()
 return f
with PdfPages(dest/'Acc13-Depth-10frames.pdf',metadata={'Title':'Relative inverse depth on MVSEC Indoor Flying 1'}) as pdf:
 f=overview(); f.savefig(dest/'Acc13-Depth-Events.png',dpi=160);f.savefig('o.png',dpi=85);pdf.savefig(f,dpi=170);plt.close(f)
 for j in range(len(ts)):
  f=main(j)
  if j==3:
   f.savefig(dest/'Acc13-Depth-IF1.png',dpi=160);f.savefig('m.png',dpi=85)
  pdf.savefig(f,dpi=170);plt.close(f)
with open(dest/'Acc13-Depth-stats.csv','w',encoding='utf-8-sig') as out:
 writer=csv.writer(out)
 writer.writerow(['model','epoch','dt1_index','time_s','end_s','rho_min','rho_p05','rho_median','rho_p95','rho_max','rho_mean','rho_spatial_std','uniform'])
 for i in ids:
  for j,t in enumerate(ts):
   a=r[i][j].astype(float)
   writer.writerow([names[i],epochs[i],z['idx'][j],t,z['end'][j],*np.percentile(a,[0,5,50,95,100]),a.mean(),a.std(),np.ptp(a)==0])
np.savez_compressed(dest/'Acc13-Depth-maps.npz',relative_inverse_depth=np.stack([r[i] for i in ids]),model_names=np.array(list(names.values())),epochs=np.array(list(epochs.values())),time_s=ts,end_s=z['end'],dt1_index=z['idx'])
