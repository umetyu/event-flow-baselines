"""Plot actual checkpoints only. Limit the x range to the late training comparison."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
import csv

dest=Path(__file__).resolve().parents[3]/'report_data/depth/final-comparison'
with (dest/'loss-aee.csv').open() as stream:
    rows=list(csv.DictReader(stream))
fig,axes=plt.subplots(1,2,figsize=(9.4,3.7))
for ax,key,title in zip(axes,['train_loss','mvsec_dt1'],['Training loss  /  UZH-FPV','Mean AEE (px)  /  MVSEC dt1']):
    for tag,label,c,marker in [('s10_08','Multi-τ · S10','#1f485c','o'),('s10_10','Miconi · S10','#ba5023','s'),('s11_10','Miconi · S11','#088579','^')]:
        rr=[r for r in rows if r['model']==tag and int(r['epoch']) in (50,100,150,200)]
        ax.plot([int(r['epoch']) for r in rr],[float(r[key]) for r in rr],marker=marker,color=c,label=label,lw=2)
    ax.set_title(title,fontsize=12,pad=10)
    ax.set_xticks([50,100,150,200])
    ax.set_xlabel('Epoch')
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0,pad=6)
    ax.grid(axis='y',alpha=.23)
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False)
fig.subplots_adjust(top=.76,bottom=.16,left=.08,right=.97,wspace=.24)
fig.savefig(dest/'loss-aee.png',dpi=160)
