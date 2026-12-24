from metrics_gt import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.linewidth':.55})
navy='#102E47'; muted='#455E73'; missing='#515769'
cmap=mpl.colors.LinearSegmentedColormap.from_list('inv',['#153B83','#397EC2','#94C9E7','#F5F5F1','#F9B891','#E76647','#A2222B'],N=513)
cmap.set_bad(missing)
norm=mpl.colors.Normalize(.4,1.6,clip=True)
def page(w,h):
 f=plt.figure(figsize=(w,h),facecolor='white')
 def label(x,y,s,fs=11,color=navy,b=False,ha='left'):
  f.text(x/w,1-y/h,s,va='center',ha=ha,color=color,fontsize=fs,weight='bold' if b else 'normal')
 def panel(x,y,a,i,j):
  ax=f.add_axes([x/w,1-(y+a)/h,a/w,a/h])
  if i=='im': ax.imshow(z['image'][j],cmap='gray',vmin=0,vmax=255,interpolation='nearest')
  elif i=='ev':ax.imshow(np.log1p(cnt[j]),vmin=0,vmax=np.log(4),cmap='gray',interpolation='nearest')
  else:ax.imshow(GT[j] if i=='gt' else pred[i][j],norm=norm,cmap=cmap,interpolation='nearest')
  ax.set_xticks([]);ax.set_yticks([])
  for sp in ax.spines.values():sp.set_edgecolor('#BCCBD3')
  if i=='im':
   ax.text(.04,.95,f'{t[j]:.3f} s',transform=ax.transAxes,ha='left',va='top',fontsize=10.5,weight='bold',color='white',bbox=dict(boxstyle='square,pad=0.19',fc=navy,ec='none',alpha=.88))
 def scale():
  cy=h-.78
  bx=w*.151
  cax=f.add_axes([bx/w,1-(cy+.13)/h,.46,.13/h])
  bar=f.colorbar(mpl.cm.ScalarMappable(norm=norm,cmap=cmap),cax=cax,orientation='horizontal',ticks=[.4,.6,.8,1,1.2,1.4,1.6])
  bar.outline.set_visible(False);bar.ax.tick_params(labelsize=10,length=0,pad=4,colors=navy)
  bar.ax.set_xticklabels(['≤0.4','0.6','0.8','1.0','1.2','1.4','≥1.6'])
  label(bx-.16,cy+.065,'Farther',11,'#245F9C',True,'right')
  label(w*.611+.16,cy+.065,'Nearer',11,'#B73828',True)
  f.add_artist(Rectangle((.752,1-(cy+.165)/h),.19/w,.19/h,transform=f.transFigure,color=missing))
  label(.752*w+.27,cy+.065,'No valid GT',10.6,muted,True)
  label(w/2,h-.17,'Each map is divided by its mean over the same valid pixels. Scores compare depth ordering within each frame.',10.4,muted,False,'center')
 return f,label,panel,scale
def score(i,j):
 row=next(v for v in rows if v['model']==models[i] and v['frame']==int(z['idx'][j]) and v['region']=='valid')
 return 'Uniform' if row['spearman']==None else f"rₛ = {row['spearman']:+.2f}"
def overview():
 w=14.8;h=11.66
 f,L,panel,scale=page(w,h)
 L(.32,.36,'How well does predicted inverse depth match the scene?',20,navy,True)
 L(.32,.79,'MVSEC   /   Indoor Flying 1      •      Affine K = 1 + depth      •      Relative inverse depth and Spearman rank correlation',12,muted)
 for k,i in enumerate(['im','gt',13,8,12]):
  x=.32+2.86*k; a=2.71
  L(x+a/2,1.22,{'im':'Camera','gt':'Ground truth'}.get(i,models.get(i)),13,navy,True,'center')
  for l,j in enumerate([3,5,8]):
   y=1.46+3.073*l
   panel(x,y,a,i,j)
   if i=='im':s='Event window start'
   elif i=='gt':s=f'GT offset {offset[j]:+.1f} ms'
   else:s=f"Epoch {int(z[f'epoch{i}'])}   ·   "+score(i,j)
   L(x+a/2,y+a+.155,s,10.6,muted,False,'center')
 scale()
 return f
def single(j):
 w=11.9;h=14.45
 f,L,panel,scale=page(w,h)
 L(.32,.35,'Relative inverse depth',20,navy,True)
 L(w-.32,.35,f'Indoor Flying 1   /   {t[j]:.3f} s',14,navy,True,'right')
 L(.32,.76,f"MVSEC   ·   Frame {z['idx'][j]}   ·   GT offset {offset[j]:+.1f} ms   ·   Valid pixels {100*valid[j].mean():.1f}%   ·   Spearman rank correlation",11.3,muted)
 for k,i in enumerate(['im','gt',13,2,4,6,8,10,12]):
  x=.32+3.805*(k%3);y=1.4+4.107*(k//3);a=3.64
  L(x,y-.19,{'im':'Camera','gt':'Ground truth'}.get(i,models.get(i)),12,navy,True)
  info={'im':'Reference','gt':'Inverse of depth'}.get(i)
  if not info:info=f"Ep. {int(z[f'epoch{i}'])}  ·  "+score(i,j)
  L(x+a,y-.19,info,9.8,muted,False,'right')
  panel(x,y,a,i,j)
 scale()
 return f
with PdfPages(out/'Acc13-GT-10frames.pdf',metadata={'Title':'MVSEC | Relative inverse depth against ground truth'}) as pdf:
 f=overview()
 f.savefig(out/'Acc13-GT-comparison.png',dpi=170)
 f.savefig('check_o.png',dpi=75)
 pdf.savefig(f,dpi=150);plt.close(f)
 for j in range(10):
  f=single(j)
  if j==3:
   f.savefig(out/'Acc13-GT-31s.png',dpi=146)
   f.savefig('check_s.png',dpi=72)
  pdf.savefig(f,dpi=150);plt.close(f)
