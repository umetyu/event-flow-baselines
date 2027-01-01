"""Recreate the two-row scatter plot from the published window summaries."""
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from speed_analysis import read_data, TAUS

d = read_data().query('covered == 1')
ink = '#162e47'
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':ink,
                     'xtick.color':ink,'ytick.color':ink,'font.size':10,'pdf.fonttype':42})
fig, axs = plt.subplots(2, 3, figsize=(11,6.6), sharey='col', sharex='row')
fig.subplots_adjust(left=.077,right=.98,top=.785,bottom=.157,hspace=.43,wspace=.23)
fig.text(.026,.946,'Coupling shares track window duration more closely than image speed',
         size=16,weight='bold')
fig.text(.027,.896,f'S21  /  Direct flow   •   Epoch 198   •   {len(d)} windows of 1,000 events   •   Four MVSEC sequences',size=11,color='#466079')
for i,(var,label,color) in enumerate([('speed_px_s','Mean image speed (px/s)','#096ca3'),('duration_ms','Window duration (ms)','#ad501b')]):
    for j,tau in enumerate(TAUS):
        ax=axs[i,j]
        y=d['abs_pct_'+tau]
        r=d[var].corr(y,method='spearman')
        ax.set_axisbelow(True)
        ax.grid(color='#dfE6ed',linewidth=.75)
        ax.scatter(d[var],y,s=19,c=color,alpha=.68,lw=.33,edgecolor='white')
        if not i:
            ax.set_title(tau+' ms',fontsize=13,weight='bold',loc='left',pad=8)
        ax.text(1,1.05,f'ρ = {r:+.2f}'.replace('-','−'),ha='right',transform=ax.transAxes,fontsize=11,color=color,weight='bold')
        ax.spines[['top','right']].set_visible(False)
        for s in ['bottom','left']:
            ax.spines[s].set_color('#8397aa')
        ax.set_xlabel(label,labelpad=4)
        ax.set_xlim(0,210 if not i else 20)
        ax.set_xticks([0,50,100,150,200] if not i else [0,5,10,15,20])
        ax.yaxis.set_major_locator(MaxNLocator(5))
        if not j:
            ax.set_ylabel('Share (%)')
        ax.tick_params(length=0,pad=4,labelsize=9)
fig.text(.027,.041,'Each pair contributes half its absolute strength to each scale. Columns use different y-axis ranges. ρ is Spearman’s rank correlation.',
         fontsize=9.5,color='#466079')
fig.savefig('speed.png',dpi=155)
fig.savefig('speed.pdf',metadata={'CreationDate':None,'ModDate':None})
