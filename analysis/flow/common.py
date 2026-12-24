from pathlib import Path
import csv,numpy as np
root=Path(__file__).resolve().parent
figdir=root/'figures'
figdir.mkdir(exist_ok=True)
rows=list(csv.DictReader((root/'data/scores.csv').open()))
seqs=['indoor_flying1','indoor_flying2','indoor_flying3','outdoor_day1']
seqnames=['Indoor 1','Indoor 2','Indoor 3','Outdoor 1']
inputs=['Voxel','5 ms','20 ms','80 ms','Multi-τ']
def get(tag):
    rr=[r for r in rows if r['run']==tag+'_w1000_seed0']
    assert len(rr)==4 and all(r['epochs']=='200' and r['metric']=='AEE' and r['suite']=='MVSEC_dt1' for r in rr)
    by={r['sequence'].removesuffix('_data'):float(r['value']) for r in rr}
    return [by[k] for k in seqs]
ts=['tsv5','tsv20','tsv80','tsvm']
ff=np.array([get('s5b_evflownet-voxel5')]+[get('s6_evflownet-'+t) for t in ts])
gru=np.array([get('s6_gru-evflownet-'+t+'-lr5e-05') for t in ['voxel5']+ts])
aff=np.array([get('s7_evflownet-'+t+'-aff1') for t in ['voxel5','tsv5']])
fm,gm,am=(a.mean(1) for a in [ff,gru,aff])
with open(root/'data/summary.csv','w') as f:
    w=csv.writer(f);w.writerow(['model','input',*seqs,'mean_AEE_px'])
    for key,names,mat in [('EV-FlowNet',inputs,ff),('ConvGRU',inputs,gru),('Affine K=1',inputs[:2],aff)]:
        for n,v in zip(names,mat):w.writerow([key,n,*v,v.mean()])
a=np.load(root/'data/frame.npz')
keys=['gt','voxel','ts20','multi']
names=['Ground truth','Voxel','Single-τ (20 ms)','Multi-τ']
valid=a['valid']
assert abs(a['interval'][0]-31.532595)<1e-5
assert valid.sum()==5548
assert np.array_equal(a['runs'],[next(r['run_id'] for r in rows if r['run'].startswith(s+'_w1000')) for s in ['s5b_evflownet-voxel5','s6_evflownet-tsv20','s6_evflownet-tsvm']])
errs={k:np.linalg.norm(a[k]-a['gt'],axis=0) for k in keys}
with open(root/'data/frame_summary.csv','w') as f:
    w=csv.writer(f);w.writerow(['method','n_pixels','median_magnitude_px','AEE_px','rightward_fraction'])
    for k,n in zip(keys,names):
        d=a[k][:,valid]
        w.writerow([n,valid.sum(),np.median(np.linalg.norm(d,axis=0)),errs[k][valid].mean(),(d[0]>0).mean()])
bullets=[
'Voxel grids had the lowest AEE (0.781 px), followed by Multi-τ (0.818 px) and the best single τ (0.887 px).',
'For single-τ inputs, 20 ms worked best with EV-FlowNet. With ConvGRU, 80 ms narrowly led 20 ms.',
'ConvGRU reduced error for all three single decay times. The largest reduction was 21.8% at 80 ms.',
'One global affine field raised error by 18.3% for voxel grids and 74.4% for the 5 ms time surface.',
'In one indoor window, all three models captured rightward motion but underestimated its magnitude.'
]
assert np.isclose(fm[0],.7812352,atol=1e-6) and np.argmin(fm[1:4])==1 and np.argmin(gm[1:4])==2
assert np.all(gm[1:4]<fm[1:4]) and np.all(aff>ff[:2])
assert np.allclose(np.round((am/fm[:2]-1)*100,1),[18.3,74.4])
assert round(100*(1-gm[3]/fm[3]),1)==21.8
(root/'meeting-points.md').write_text('# Event-based optical flow\n\n'+'\n'.join('- '+b for b in bullets)+'\n\n**Next comparison** — Hebbian augmentation.\n\nMean AEE in pixels over four MVSEC dt1 sequences. Lower is better. Each model trained for 200 epochs with seed 0. We used the checkpoint with the lowest training loss.\n')

