"""Plot convergence diagnostics from the saved epoch logs. No test data used."""
import csv
import math
from pathlib import Path
from statistics import mean, median

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

ROOT = Path(__file__).resolve().parents[2] / 'report_data'
OUT = ROOT / 'convergence'
OUT.mkdir(exist_ok=True)
KEYS = ('loss', 'val_loss_od2', 'aee_od2_dt1')
GROUPS = [
    ('direct', 'Direct flow   /   Multi-τ and Hebbian models',
     [('s10_07', 'Multi-τ'), ('s14_02', 'S14 Pixel'), ('s14_04', 'S14 Oja'), ('s21_01', 'S21 CNN + Oja')]),
    ('fixed', 'Direct flow   /   Voxel and accumulated time surfaces',
     [('s5b', 'Voxel 5'), ('s10_01', '5 ms'), ('s10_03', '20 ms'), ('s10_05', '80 ms')]),
    ('voxel_depth', 'Affine + depth   /   Voxel 5',
     [('s10_13', 'S10'), ('s15_02', 'S15 Centered'), ('s17_01', 'S17'), ('s18_01', 'S18')]),
    ('ts_depth', 'Affine + depth   /   Accumulated time surface, 20 ms',
     [('s10_04', 'S10'), ('s15_05', 'S15 Centered'), ('s17_02', 'S17'), ('s18_02', 'S18')]),
]
COLORS = ['#355DA8', '#078171', '#B86900', '#AB3476']
INK, MUTED = '#152B45', '#4D6276'
mpl.rcParams.update({'font.family':'DejaVu Sans', 'text.color':INK, 'axes.labelcolor':MUTED,
                     'xtick.color':MUTED, 'ytick.color':MUTED, 'font.size':11})


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def load():
    dataset, stats = {}, []
    for r in read(ROOT/'kuma/min_loss.csv'):
        name = r['run']
        folder = ROOT if name.startswith('s5b_') else ROOT/'kuma'
        if int(r['epochs_done']) == 0:
            continue
        rows = read(folder/'metrics'/(name+'.csv'))
        n = len(rows)
        assert n == int(r['epochs_done']) and [int(i['epoch']) for i in rows] == list(range(n))
        if n < 40:
            continue
        series = {k: [float(row[k]) if row.get(k) else None for row in rows] for k in KEYS}
        dataset[name] = series
        out = dict(run=name, n=n, first_start=n-39, first_end=n-20, last_start=n-19, last_end=n)
        for k, vals in series.items():
            for label, func in [('mean',mean), ('median',median)]:
                key = k+'_'+label
                a = vals[-40:-20]
                b = vals[-20:]
                first, last, change = '', '', ''
                if None not in a+b and all(map(math.isfinite,a+b)):
                    first, last = func(a), func(b)
                    change = 100*(last/first-1) if first else ''
                out.update({key+'_first':first, key+'_last':last, key+'_change_pct':change})
        stats.append(out)
    with (OUT/'late_epochs.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f, list(stats[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(stats)
    return dataset


def draw(data, dest, title, group):
    fig, axes = plt.subplots(2,2,figsize=(12.4,7.7))
    fig.subplots_adjust(left=.082, right=.969, bottom=.125, top=.777, wspace=.225, hspace=.51)
    fig.text(.04,.929,title,fontsize=20,weight='bold')
    panels = [('Training loss', 'loss', 1), ('Training loss, zoomed in','loss',100),
              ('Validation loss on OD2','val_loss_od2',100),
              ('Validation AEE on OD2 (px)','aee_od2_dt1',100)]
    for ax, (header,key,start) in zip(axes.flat,panels):
        ax.set_title(header,loc='left',pad=10,fontsize=13,weight='bold')
        ax.set_xlim(start,200)
        ax.set_xticks([1,50,100,150,200] if start==1 else [100,120,140,160,180,200])
        ax.set_xlabel('Epoch',labelpad=4,fontsize=10)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
        ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f' if key=='aee_od2_dt1' or start==1 else '%.3f'))
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.grid(axis='y',color='#D8E1E9',lw=.85)
        ax.tick_params(length=0,pad=6,labelsize=10)
        ax.margins(y=.11)
        for (prefix,label),color in zip(group,COLORS):
            series, = [v for name,v in data.items() if name.startswith(prefix+'_')]
            vals = series[key]
            if None in vals:
                continue
            n = len(vals)
            if n<200:
                label += f' ({n} ep.)'
            fn = median if key=='aee_od2_dt1' else mean
            x = range(start,n+1)
            y = [fn(vals[max(0,i-10):i]) for i in x]
            ax.plot(x,y,color=color,lw=2.1, label=label,solid_capstyle='round')
            ax.scatter(n,y[-1],s=28,fc=color,ec='white',lw=.7,clip_on=False,zorder=5)
    fig.legend(*axes[0,0].get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.035,.907),
               ncol=4,frameon=False,handlelength=2.4,columnspacing=2,fontsize=11.5)
    note = 'Trailing 10 epochs (shorter at the start). Loss shows the mean and AEE shows the median.'
    if dest=='fixed':
        note += ' No per-epoch OD2 AEE for Voxel 5.'
    fig.text(.04,.029,note,color=MUTED,fontsize=10)
    fig.savefig(OUT/(dest+'.png'),dpi=150,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    data = load()
    for group in GROUPS:
        draw(data,*group)
    if any(n.startswith('s22_') and len(d['loss']) >= 100 for n,d in data.items()):
        draw(data, 'filter_update', 'Direct flow   /   Spatial filtering and local updates', [
            ('s14_03', 'Mean + pairs'), ('s14_04', 'Mean + Oja'),
            ('s22_01', 'CNN + pairs'), ('s21_01', 'CNN + Oja')])
