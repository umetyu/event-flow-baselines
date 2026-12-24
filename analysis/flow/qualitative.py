from common import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.labelcolor':'#24364B','text.color':'#142941','xtick.color':'#486178','ytick.color':'#486178'})
fig=plt.figure(figsize=(13.5,7.15),facecolor='white')
ink='#152D48'
yy,xx=np.where(valid)
points=[]
for r in range(8,256,21):
 for c in range(8,256,21):
    delta=(xx-c)**2+(yy-r)**2
    if min(delta)<=9**2:points.append(np.argmin(delta))
points=np.unique(points)
x,y=xx[points],yy[points]
with open(root/'data/quiver.csv','w') as f:
 w=csv.writer(f);w.writerow(['x','y',*[k+'_'+d for k in keys for d in ('u','v')]])
 for u,v in zip(x,y):w.writerow([u,v,*[val for k in keys for val in a[k][:,v,u]]])
cm=LinearSegmentedColormap.from_list('err',['#157878','#39bbb1','#f6cb53','#f36a39','#a62342'])
def panel(x0,y0):
 ax=fig.add_axes([x0,y0,.221,.4173]);ax.set(xlim=(-5,260),ylim=(260,-5));ax.set_aspect('equal')
 ax.set_axis_off()
 return ax
for j,(k,label) in enumerate(zip(keys,names)):
 x0=.016+j*.25
 ax=panel(x0,.513)
 ax.set_title(label,size=14,weight='bold',pad=7)
 ax.scatter(xx,yy,s=.62,c='#c8d4db',marker='s',linewidths=0,alpha=.7)
 u,v=a[k][:,y,x]
 ax.quiver(x-u*3.3,y-v*3.3,u,v,angles='xy',scale_units='xy',scale=1/6.6,width=.0051,headwidth=3.2,headlength=3.5,headaxislength=3.1,color=ink if j==0 else '#005E68')
 ax.text(.5,-.029,'Median length  %.2f px'%np.median(np.linalg.norm(a[k][:,valid],axis=0)),ha='center',va='top',transform=ax.transAxes,fontsize=12.5)
 ax=panel(x0,.035)
 ax.add_patch(plt.Rectangle((-5,-5),265,265,color='#0c2135',zorder=-2))
 if not j:
    events=a['events']
    for plane,color in [(1,'#ff9a7c'),(0,'#76dfe4')]:
        ym,xm=np.where(events[plane]>0)
        ax.scatter(xm,ym,c=color,s=1.75,marker='s',linewidths=0,alpha=.93)
    txt='Input events  (+ / −)'
 else:
    sc=ax.scatter(xx,yy,c=errs[k][valid],s=2.4,marker='s',linewidths=0,cmap=cm,vmin=0,vmax=2)
    txt='Window AEE  %.3f px'%errs[k][valid].mean()
 ax.text(.5,-.025,txt,ha='center',va='top',transform=ax.transAxes,fontsize=12.5)
for ax in fig.axes:
    pos=ax.get_position()
    ax.set_position([pos.x0,pos.y0*.92+.075,pos.width,pos.height*.92])
fig.set_size_inches(13.5,7.15/.92)
fig.text(.017,.028,'Positive',color='#047788',size=11,weight='bold')
fig.text(.079,.028,'Negative',color='#b4472f',size=11,weight='bold')
fig.text(.174,.028,'Arrows magnified 6.6×',size=11)
fig.text(.432,.028,'Endpoint error (px)',size=11)
cb=fig.colorbar(sc,cax=fig.add_axes([.56,.032,.401,.016]),orientation='horizontal',ticks=[0,.5,1,1.5,2])
cb.ax.set_xticklabels(['0','0.5','1','1.5','≥2'])
cb.outline.set_visible(False)
cb.ax.tick_params(length=0,labelsize=10,pad=2)
fig.savefig(figdir/'05-flow.pdf')
fig.savefig(figdir/'05-flow.png',dpi=220)
print('arrows',len(points))

