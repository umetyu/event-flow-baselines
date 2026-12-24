from analyze import *
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator,PercentFormatter
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':10,'text.color':'#182f40','axes.labelcolor':'#314758','xtick.color':'#425b6b','ytick.color':'#425b6b','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.axisbelow':True})
fig=plt.figure(figsize=(11.8,7.3),facecolor='white')
fig.text(.062,.93,'Image speed and time-scale weighting',fontsize=22,weight='bold')
fig.text(.063,.884,'Differentiable Hebbian   /   Epoch 171   /   MVSEC dt1   /   385 windows with 1,606,202 valid pixel observations',fontsize=11,color='#465c69')
colors=['#3969af','#008272','#8164b3','#ce501a']
labels=['Indoor Flying 1','Indoor Flying 2','Indoor Flying 3','Outdoor Day 1']
handles=[Line2D([],[],marker='o',ms=6,linestyle='none',color=c,label=l) for c,l in zip(colors,labels)]
fig.legend(handles=handles,loc='center',bbox_to_anchor=(.5,.825),ncol=4,columnspacing=2,frameon=False,handletextpad=.25)
fig.text(.065,.757,'A    Across windows',size=12,weight='bold')
for j,t in enumerate(taus):
    left=.079+j*.313
    ax=fig.add_axes([left,.47,.256,.222])
    for (k,v),c in zip(groups.items(),colors):
        ax.scatter(col(v,'speed_px_s'),vals(v,'share')[:,j]*100,color=c,alpha=.62,s=11,linewidths=0)
    ax.set_title(f'τ = {t} ms',fontsize=11,weight='bold',pad=8)
    ax.grid(axis='both',color='#e6ebef',lw=.75)
    ax.tick_params(length=0,pad=5,labelsize=9)
    ax.set_xlim(-3,215);ax.set_xticks([0,50,100,150,200])
    ax.yaxis.set_major_locator(MaxNLocator(5,integer=True))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
    if j==0:ax.set_ylabel('Weight share',fontsize=10)
    if j==1:ax.set_xlabel('Mean ground-truth image speed (px/s)',fontsize=10)
fig.text(.065,.337,'B    Spearman correlation by sequence',size=12,weight='bold')
rows=list(groups.values())
for j,(x,lab,key) in enumerate([(.355,'Across windows','rho'),(.695,'Within windows','pixel_rho')]):
    ax=fig.add_axes([x,.105,.26,.158])
    mat=np.stack([stats(r)[key] for r in rows])
    ax.imshow(mat,aspect='auto',cmap=mpl.colors.LinearSegmentedColormap.from_list('flat',['#d8e7fa','#f7f9fa','#fad6c3']),vmin=-.38,vmax=.38)
    for r in range(4):
        for i in range(3):
            ax.text(i,r,f'{mat[r,i]:+.3f}'.replace('-', '−'),ha='center',va='center',size=10.2)
    ax.set_xticks(range(3),['5 ms','20 ms','80 ms']);ax.xaxis.tick_top()
    ax.tick_params(length=0,labelsize=9)
    ax.set_title(lab,fontsize=10.7,pad=5,weight='bold')
    ax.set_yticks(range(4),[])
    if j==0:
        for r,(label,v,c) in enumerate(zip(labels,rows,colors)):
            ax.text(-3.84,r,label,ha='left',va='center',size=10,color=c,weight='bold',clip_on=False)
            ax.text(-.83,r,f'{len(v)} windows',ha='right',va='center',size=9.5,clip_on=False)
fig.text(.065,.052,'Weight shares use absolute coefficients before multiplication by the time surface. Each dot represents one window.',size=9,color='#465c69')
fig.text(.065,.029,'Within-window values average pixel-level correlations across windows. Speed measures image motion in pixels per second.',size=9,color='#465c69')
for ext in ('pdf','png'):
    fig.savefig(root/('speed-and-tau.'+ext),dpi=210)
fig.savefig(root/'preview.png',dpi=90)

