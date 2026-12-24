from pathlib import Path
import csv
import numpy as np
from scipy.stats import spearmanr, rankdata
from collections import OrderedDict
import sys
from io import StringIO
root=Path(__file__).resolve().parent
with open(root/'windows.csv') as f:
    source=list(csv.DictReader(f))
assert len(source)>0
groups=OrderedDict()
for row in source:
    groups.setdefault(row['sequence'],[]).append(row)
taus=[5,20,80]
def col(rows,key):
    return np.array([float(r[key]) for r in rows])
def vals(rows,key):
    return np.array([col(rows,key+'_'+str(t)) for t in taus]).T
def corr(x,y):
    return np.array([np.corrcoef(x,v)[0,1] for v in y.T])
def rankcorr(x,y):
    return corr(rankdata(x),rankdata(y,axis=0))
def stats(rows):
    s=col(rows,'speed_px_s')
    m=vals(rows,'share')
    lo=s<=np.quantile(s,.2)
    hi=s>=np.quantile(s,.8)
    return dict(rho=rankcorr(s,m),pearson=corr(s,m),raw_rho=rankcorr(s,vals(rows,'raw')),
         abs_rho=rankcorr(s,vals(rows,'weight_abs')),contrib_rho=rankcorr(s,vals(rows,'contribution')),
         pixel_rho=vals(rows,'within_rho').mean(0),pixel_r=vals(rows,'within_pearson').mean(0),
         pixel_raw=vals(rows,'within_raw_rho').mean(0),
         slow_window_pct=m[lo].mean(0)*100,fast_window_pct=m[hi].mean(0)*100,
         slow_pixel_pct=vals(rows,'low').mean(0)*100,fast_pixel_pct=vals(rows,'high').mean(0)*100)
if __name__=='__main__':
 summaries=[]
 for key,rows in list(groups.items())+[('pooled',source)]:
    d=stats(rows)
    print(key,len(rows),int(col(rows,'valid_pixels').sum()),np.round(np.percentile(col(rows,'speed_px_s'),[0,20,50,80,100]),1))
    for k,v in d.items():print(k,v.round(4))
    for j,t in enumerate(taus): summaries.append(dict(sequence=key,tau_ms=t,windows=len(rows),**{k:v[j] for k,v in d.items()}))
 if len(groups)==4:
    vs=np.array([list(stats(rows).values()) for rows in groups.values()])
    for j,t in enumerate(taus):summaries.append(dict(sequence='macro_average',tau_ms=t,windows=len(source),**{k:v[j] for k,v in zip(d,vs.mean(0))}))
    print('mean',vs.mean(0).round(4))
    with open(root/'correlations.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=summaries[0].keys());w.writeheader();w.writerows(summaries)

