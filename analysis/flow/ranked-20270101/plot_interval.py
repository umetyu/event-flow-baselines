from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import csv
mpl.rcParams.update({'font.size':9,'pdf.fonttype':42,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False})
root=Path('../../..')
rd=root/'report_data/kuma'
data=np.load('representative.npz')
base=data
sweep=data['scores']
selected=sweep[np.lexsort((sweep[:,-1],sweep[:,-2]))[0]]
assert int(data['idx'])==int(selected[0]) and selected[-2]==0
assert np.allclose(selected[1:3],data['interval'])
for i,k in enumerate(('voxel','aff','ad','multi','cnn')):
    aee=np.linalg.norm(data[k]-data['gt'],axis=0)[data['valid']].mean()
    assert abs(aee-selected[4+i]) < 0.00001
np.savetxt('interval_scores.csv',sweep,delimiter=',',comments='',
           fmt=['%d','%.7f','%.7f','%d']+['%.8f']*5+['%d','%.8f'],
           header='index,start_s,end_s,valid_pixels,voxel_direct,voxel_affine,voxel_affine_depth,multi_direct,cnn_hebbian_direct,rank_penalty,rmse_vs_means_px')
print('selected', selected, 'matching', (sweep[:,-2]==0).sum(), 'total',len(sweep))
mask=data['valid']
gt=data['gt']
navy='#17334b'
teal='#00796f'
blue='#3365af'
clay='#bf5026'
fig=plt.figure(figsize=(7.04,4.21))
clr=mpl.colors.LinearSegmentedColormap.from_list('speed',['#274764','#25798a','#00a58f','#91c146','#ffbd35','#e45e29'])
norm=mpl.colors.Normalize(0,3.5)
s=np.zeros(mask.shape)
for i,(key,lab) in enumerate([('gt','Ground truth'),('voxel','Voxel · Direct'),('aff','Voxel · Affine'),('ad','Voxel · Affine + Depth'),('events','Input events'),('multi','Multi-τ · Direct'),('cnn','CNN + Hebbian · Direct')]):
 row=i//4;col=i%4
 ax=fig.add_axes([.004+col*.25,.558-row*.458,.235,.393])
 ax.set_xticks([]);ax.set_yticks([]);ax.set_frame_on(False)
 ax.set_title(lab,fontsize=8.1,fontweight='bold',pad=4,color=navy)
 if key=='events':
  ev=base['events']
  print('ev',ev.shape)
  im=np.empty((256,256,3));im[:]=mpl.colors.to_rgb('#0d2030')
  im[ev[0]>0]=mpl.colors.to_rgb('#68ded1')
  im[ev[1]>0]=mpl.colors.to_rgb('#ff9967')
  ax.imshow(im,interpolation='nearest')
 else:
  z=base[key] if key=='voxel' else data[key]
  mag=np.linalg.norm(z,axis=0)
  im=clr(norm(mag))[...,:3]
  im[~mask]=mpl.colors.to_rgb('#0d2030')
  ax.imshow(im,interpolation='nearest')
  arrows=[]
  for y in range(4,242,25):
   for x in range(4,242,25):
    sl=np.s_[y:y+23,x:x+23];a=mask[sl]
    if a.sum()>=24:
     yy,xx=np.nonzero(a)
     u,v=z[:,sl[0],sl[1]][:,a].mean(1)
     arrows.append([xx.mean()+x,yy.mean()+y,u,v])
  ax.quiver(*np.array(arrows).T,angles='xy',scale_units='xy',scale=.115,width=.006,color='white',headwidth=3.3,headlength=4,headaxislength=3.4,pivot='mid')
  if key!='gt':
   err=np.linalg.norm(z-gt,axis=0)[mask].mean()
   ax.text(.97,.037,f'{err:.3f} px',ha='right',color='white',transform=ax.transAxes,fontsize=8.1,fontweight='bold',bbox=dict(fc='#0d2030',pad=1.6,ec='none'))
 ax.set_xlim(-.5,255.5);ax.set_ylim(255.5,-.5)
fig.text(.76,.455,"Same time interval",fontsize=8.8,weight="bold",color=navy)
fig.text(.76,.408,f"{selected[1]:.3f}–{selected[2]:.3f} s" ,fontsize=8.5,color=navy)
fig.text(.76,.333,"Scored pixels",fontsize=8.8,weight="bold",color=navy)
fig.text(.76,.286,f"{int(mask.sum()):,} in each panel" ,fontsize=8.5,color=navy)
fig.text(.76,.211,"Panel values",fontsize=8.8,weight="bold",color=navy)
fig.text(.76,.165,"AEE for this interval",fontsize=8.5,color=navy)
fig.text(.005,.027,'Event polarity',size=8.2,color=navy)
fig.text(.13,.027,'+ ON',size=8.3,color=teal,weight='bold')
fig.text(.19,.027,'− OFF',size=8.3,color=clay,weight='bold')
fig.text(.337,.027,'Flow magnitude (px)',size=8.2,color=navy)
cax=fig.add_axes([.526,.045,.457,.021])
cb=fig.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=clr),cax=cax,orientation='horizontal',ticks=[0,1,2,3,3.5])
cb.outline.set_visible(False);cb.ax.tick_params(labelsize=7.6,length=0,pad=1)
cb.set_ticklabels(['0','1','2','3','3.5+'])
fig.savefig('flow.pdf',dpi=380)
fig.savefig('flow.png',dpi=150)
rows=list(csv.DictReader((rd/'min_loss.csv').open()))
def row(n):return next(r for r in rows if r['run'].startswith(n+'_'))
def score(n):return float(row(n)['mvsec_dt1'])
plt.close(fig)
fig,ax=plt.subplots(figsize=(3.40,1.72))
fig.subplots_adjust(left=.327,right=.934,bottom=.228,top=.77)
for i,(label,keys) in enumerate([('Voxel',['s5b','s7_evflownet-voxel5-aff1','s17_01']),('Multi-τ',['s10_07','s23_05','s23_04']),('CNN + Hebbian',['s21_01',None,'s23_01'])]):
 y=2-i
 ax.axhline(y,color='#e3e9ee',lw=.8,zorder=-1)
 for j,(k,marker,c) in enumerate(zip(keys,['o','s','D'],[teal,clay,blue])):
  if k is None:continue
  ax.plot(score(k),y+[.12,0,-.16][j],marker=marker,color=c,mec='white',mew=.55,ms=6.4,lw=0,label=['Direct','Affine','Affine + Depth'][j] if i==0 else None)
ax.set_yticks([2,1,0],['Voxel','Multi-τ','CNN + Hebbian'])
ax.set_ylim(-.45,2.45);ax.set_xlim(.755,.994)
ax.set_xticks([.76,.81,.86,.91,.96])
ax.tick_params(colors=navy,length=0,pad=3,labelsize=8.4)
ax.spines['left'].set_visible(False);ax.spines['bottom'].set_color('#c1ccd4')
ax.legend(loc='lower center',bbox_to_anchor=(.26,1.025),frameon=False,ncol=3,fontsize=8.1,handlelength=.85,handletextpad=.3,columnspacing=1.05)
ax.set_xlabel('Mean AEE (px)   ·   lower is better',fontsize=8.2,color=navy,labelpad=3)
fig.savefig('scores.pdf')
