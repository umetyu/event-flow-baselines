"""Join S15 depth results to IF1 motion summaries by frame and timestamp."""
import sys
import csv
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

root = Path(__file__).resolve().parents[3] / 'report_data'
out = root/'paired'
def read(p):
    with p.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

motion = {int(x['frame']):x for x in read(out/'if1-motion.csv')}
scores = read(root/'kuma/metrics/gt-s15-ep200-frames.csv')
assert len(motion)==10
result = []
for model in ('s15_05','s15_06'):
    for region in ('valid','event'):
        selected = [r for r in scores if r['model'].startswith(model) and r['region']==region]
        assert len(selected)==10 and {int(r['frame']) for r in selected}==set(motion)
        for row in selected:
            m = motion[int(row['frame'])]
            assert abs(float(m['start_s'])-float(row['time_s'])) < 1e-6
            assert m['gt_index']==row['gt_index'] and row['epoch']=='200'
        def array(k):
            return np.array([float(motion[int(r['frame'])][k]) for r in selected])
        gain = np.array([float(r['uniform_mae'])-float(r['relative_inverse_depth_mae']) for r in selected])
        rank = np.array([float(r['spearman']) for r in selected])
        win = gain > 0
        for feature in ['speed_m_s','angular_deg_s','speed_3dt_m_s','angular_3dt_deg_s']:
            x = array(feature)
            def corr(y):
                return spearmanr(x,y).statistic
            leave = [spearmanr(np.delete(x,i),np.delete(gain,i)).statistic for i in range(10)]
            item = dict(model=model,region=region,motion=feature,wins=int(win.sum()),losses=int((~win).sum()),
                        mean_win=x[win].mean(),mean_loss=x[~win].mean(),rho_gain=corr(gain),
                        rho_depth_rank=corr(rank),loo_min=min(leave),loo_max=max(leave))
            result.append(item)
            print(model,region,feature,*[round(float(v),3) for v in list(item.values())[3:]])
with (out/'if1-motion-stats.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(result[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(result)

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'svg.hashsalt':'if1-motion','font.size':10,'axes.spines.top':False,
                     'axes.spines.right':False, 'axes.spines.left':False,'axes.spines.bottom':False})
fig,axes=plt.subplots(2,2,figsize=(10,6.2),sharex='col',sharey=True)
fig.subplots_adjust(left=.12,bottom=.16,right=.97,top=.79,wspace=.1,hspace=.28)
fig.text(.055,.935,'Depth accuracy and camera motion',fontsize=19,weight='bold',color='#152f42')
fig.text(.055,.885,'Indoor Flying 1   /   10 windows of 31.86 ms   /   S15 · accumulated TS 20 ms · epoch 200',color='#456075',fontsize=11)
fig.text(.055,.037,'Positive values mean lower relative inverse-depth MAE than a uniform map. Each dot represents one window.',color='#456075',fontsize=10)
for i,(key,name,color) in enumerate([('s15_05','Centered','#00776f'),('s15_06','Smooth','#3554a1')]):
    subset = [r for r in scores if r['region']=='valid' and r['model'].startswith(key)]
    y=np.array([float(r['uniform_mae'])-float(r['relative_inverse_depth_mae']) for r in subset])
    for j,(k,label) in enumerate([('speed_m_s','Translation speed (m/s)'),('angular_deg_s','Angular speed (deg/s)')]):
        ax=axes[i,j]
        x=np.array([float(motion[int(r['frame'])][k]) for r in subset])
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e3ecee')
        ax.axhline(0,color='#637984',linewidth=1)
        ax.scatter(x,y,color=color,s=49,edgecolors='white',linewidth=.9,zorder=3)
        ax.set_xlim((.15,.83) if j==0 else (0,21))
        ax.set_ylim(-.083,.083)
        ax.set_yticks([-.06,-.03,0,.03,.06])
        ax.tick_params(length=0,pad=5,labelcolor='#496276')
        ax.set_title(name,loc='left',fontsize=12,weight='bold',color=color,pad=7)
        ax.set_title(f'Spearman ρ = {spearmanr(x,y).statistic:+.2f}',loc='right',fontsize=10,color='#496276',pad=7)
        if i==1: ax.set_xlabel(label,labelpad=8)
        if j==0: ax.set_ylabel('MAE reduction',labelpad=10)
        for a,b,r in zip(x,y,subset):
            if r['frame'] in ('950','1061'):
                ax.annotate(r['frame'],(a,b),xytext=((-24,6) if j and r["frame"]=="950" else (7,4)),textcoords='offset points',fontsize=9,color=color)
fig.savefig(out/'if1-motion.svg',metadata={'Date':None})
if len(sys.argv)>1: fig.savefig(sys.argv[1],dpi=120)
svg=out/'if1-motion.svg'
svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
