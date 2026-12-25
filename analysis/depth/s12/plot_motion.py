"""Plot IF1 mean flows for the two early S12 checkpoints."""
import csv,sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
d=Path(sys.argv[1])
with (d/'motion.csv').open() as stream:
    rows=list(csv.DictReader(stream))
fig,axes=plt.subplots(2,1,figsize=(9,4.9),sharex=True)
x=np.arange(len(rows))
for ax,axis,title in zip(axes,'xy',('Horizontal','Vertical')):
    ax.axhline(0,color='#8492a4',lw=0.8)
    for k,label,color,symbol in [(f'mean_gt_{axis}','Ground truth','#182a45','o'),(f'mean_{axis}6','Fixed 80 ms · epoch 6','#087d76','s'),(f'mean_{axis}10','Miconi · epoch 4','#c35524','^')]:
        ax.plot(x,[float(r[k]) for r in rows],marker=symbol,lw=1.8,ms=5,label=label,color=color)
    ax.set_ylabel(title+' (px)')
    ax.spines[['top','right','left','bottom']].set_visible(False)
    ax.grid(axis='y',alpha=.16)
    ax.tick_params(length=0,pad=6)
axes[0].legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=3,frameon=False)
axes[1].set_xticks(x,[r['frame'] for r in rows])
axes[1].set_xlabel('Indoor Flying 1   /   sampled frame index (uneven time intervals)',labelpad=10)
fig.suptitle('Mean optical flow at valid event pixels  ·  S12',fontsize=15,weight='bold')
fig.subplots_adjust(left=.10,right=.98,top=.82,bottom=.16,hspace=.21)
fig.savefig(d/'mean-flow.png',dpi=160)
