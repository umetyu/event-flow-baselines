"""Aggregate matched dt1 samples by sequence, then equally by sequence."""
import csv
from pathlib import Path
import numpy as np

base = Path(__file__).resolve().parents[3] / 'report_data'
dest = base/'depth/final-comparison'
def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))
def write(name,rows):
    with (dest/name).open('w',newline='') as stream:
        w = csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
runs = {r['run'][:6]:r for r in read(base/'kuma/scores.csv') if r['run'].startswith(('s10_','s11_'))}
assert len(runs)==15
detail=[]
for seq in ('indoor_flying1','indoor_flying2','indoor_flying3','outdoor_day1'):
    raw=read(dest/(seq+'.csv'))
    for tag in runs:
        rr=[r for r in raw if r['sampled']=='1' and r['model']==tag]
        assert len(rr)==len(set(r['frame'] for r in rr))>0
        def vec(name):
            return np.array([float(r[name]) if r.get(name) else np.nan for r in rr])
        def mean(a):
            return np.nanmean(a) if np.isfinite(a).any() else ''
        gt=np.stack((vec('gt_x'),vec('gt_y')),1)
        est=np.stack((vec('pred_x'),vec('pred_y')),1)
        moving=np.linalg.norm(gt,axis=1)>0.5
        assert moving.any()
        data=dict(model=tag,sequence=seq,n=len(rr),moving=int(moving.sum()),
                  direction_pct=100*((gt*est).sum(1)[moving]>0).mean(),
                  bias=mean(vec('mean_err')),centered=mean(vec('centered')),
                  sample_aee=mean(vec('aee')),flat_aee=mean(vec('uniform')),
                  depth_gain=mean(vec('uniform')-vec('aee')),effect=mean(vec('effect')),
                  flat_pct=100*(vec('sd')<1e-6).mean() if rr[0]['sd'] else '',
                  depth_n=int(np.isfinite(vec('mae_all')).sum()) if rr[0]['sd'] else '',
                  rank_n=int(np.isfinite(vec('rank_all')).sum()) if rr[0]['sd'] else '')
        for region in ['all','event']:
            for key in ['mae','baseline','rank']:
                k=key+'_'+region
                data[k]=mean(vec(k))
        detail.append(data)
write('sequences.csv',detail)
results=[]
for tag,run in runs.items():
    rows=[r for r in detail if r['model']==tag]
    accum=dict(model=tag,mvsec_dt1_200=float(run['epoch200_mvsec_dt1']))
    for key in list(rows[0])[2:]:
        values=[float(r[key]) for r in rows if r[key]!='']
        if key in ('n','moving','depth_n','rank_n'):
            accum[key]=int(sum(values)) if values else ''
        else:
            accum[key]=np.mean(values) if len(values)==4 else ''
    results.append(accum)
write('summary.csv',results)
for r in results:
    print(r['model'],*(round(v,4) if v!='' else '-' for v in list(r.values())[1:]))

history=[]
for tag,run in runs.items():
    rows=read(base/'kuma/metrics'/(run['run']+'.csv'))
    assert [int(r['epoch']) for r in rows]==list(range(200))
    for row in rows:
        if row['aee_mvsec_dt1']:
            history.append(dict(model=tag,epoch=int(row['epoch'])+1,train_loss=row['loss'],
                                val_loss_od2=row['val_loss_od2'],mvsec_dt1=row['aee_mvsec_dt1']))
write('loss-aee.csv',history)
