"""Frozen checkpoint diagnostics. Run from the S11 code root on Kuma."""
import csv, os, tempfile
from pathlib import Path
import h5py
import numpy as np
import torch
from scipy.stats import spearmanr
from configs.parser import YAMLParser
from models.model import EVFlowNet
from dataloader.h5 import H5Loader
from dataloader.encodings import events_to_voxel, binary_search_array
from utils.utils import model_input
from train_flow import build_validation_sets

torch.set_num_threads(3)
out = Path(__file__).resolve().parent
scratch = Path.cwd().parent.parent
s10 = scratch / 'evflow-acc13-20261224'
s11 = scratch / 'evflow-depthgn-20261224'
models = {}
for folder, manifest in [(s10, 'acc13.txt'), (s11, 'depth2.txt')]:
    for name in Path(manifest).read_text().splitlines():
        tag = name[:6]
        config = YAMLParser('configs/exp/'+name+'.yml').config
        if tag == 's10_10':
            cfg = next(c for k,_,c in build_validation_sets(config) if k=='aee_mvsec_dt1')
        net = EVFlowNet(config['model'].copy())
        ckpt, = (folder/'runs'/name).glob('mlruns/*/*/artifacts/checkpoints/last_state.pth')
        st = torch.load(ckpt,map_location='cpu',weights_only=False)
        assert int(st['epoch']) == 199
        net.load_state_dict(st['model'],strict=True)
        del st
        models[tag] = net.cuda().eval()
        print('loaded',tag)
assert len(models)==15
y,x = np.mgrid[-1:1:256j,-1:1:256j]


def metrics(tag, net, stack, voxel, cnt, scale, gt, valid, z):
    i = int(tag[-2:])
    if i == 13:
        inp = voxel
    elif i >= 9:
        inp = stack
    elif i >= 7:
        inp = stack[:,-1]
    else:
        k = (i-1)//2
        inp = stack[:,-1,[k,k+3]]
    pred = net(inp,cnt)
    flow = pred['flow'][-1][0].cpu().numpy()*scale
    assert np.isfinite(flow).all()
    def aee(f, mask=valid):
        return float(np.linalg.norm(f-gt,axis=0)[mask].mean())
    avg = gt[:,valid].mean(1)
    est = flow[:,valid].mean(1)
    stats = dict(model=tag, aee=aee(flow), mean_err=np.linalg.norm(est-avg),
                 gt_x=avg[0],gt_y=avg[1],pred_x=est[0],pred_y=est[1],
                 centered=aee(flow-(est-avg)[:,None,None]))
    if 'relative_inverse_depth' not in pred:
        return stats
    rho = pred['relative_inverse_depth'][0,0].cpu().numpy().astype(float)
    assert np.isfinite(rho).all() and rho.min()>0 and abs(rho.mean()-1)<1e-4
    a,b,c,d,e,f = net.affine.fc(net.multires_unet.bottleneck.mean((2,3))).tanh().flatten().cpu().numpy().astype(float)*scale
    linear = np.array([a*x+b*y+c, d*x+e*y+f])
    parallax = np.array([c+(a+e)*x/2,f+(a+e)*y/2])
    assert np.max(np.abs(linear+(rho-1)*parallax-flow)) < 1e-4
    mask = np.isfinite(z) & (z>0)
    stats.update(sd=rho.std(),uniform=aee(linear),effect=np.linalg.norm(flow-linear,axis=0)[valid].mean())
    for region,subset in [('all',mask),('event',mask&valid)]:
        if subset.sum()<100:
            continue
        inv = 1/z[subset].astype(float)
        inv /= inv.mean()
        r = rho[subset]/rho[subset].mean()
        stats['mae_'+region] = np.abs(inv-r).mean()
        stats['baseline_'+region] = np.abs(inv-1).mean()
        if r.std()>1e-6 and inv.std()>1e-6:
            stats['rank_'+region] = spearmanr(inv,r).statistic
    return stats


@torch.inference_mode()
def check(seq, directory):
    directory.mkdir()
    file = Path(os.environ['EVFLOW_DATA'])/'MVSEC'/(seq+'_data.h5')
    (directory/file.name).symlink_to(file)
    cfg['data']['path'] = str(directory)+'/'
    loader = H5Loader(cfg,6)
    source = loader.open_files[0]
    stamps = np.array(loader.open_files_flowmaps[0].ts)
    n = len(stamps)-1
    base = set(np.floor((np.arange(32)+0.5)*n/32).astype(int))
    extra = {450,700,950,977,1000,1030,1061,1300,1550,1800} if seq=='indoor_flying1' else set()
    frames = sorted(base|extra)
    print(seq,n,frames)
    hits = np.zeros(256*256,dtype=np.float32)
    events = source['events']
    rows = []
    times = events['ts'][:]
    edges = np.array([binary_search_array(times, ts) for ts in stamps])
    del times
    with h5py.File(s10/'depth_gt'/(seq+'_gt.hdf5'),'r') as h:
        left = h['davis/left']
        ts = left['depth_image_raw_ts'][:].reshape(-1)
        # Recreate the cumulative per-window hot pixel mask in bounded blocks.
        for start in range(0,max(frames)+1,128):
            stop = min(start+128,max(frames)+1)
            lo, hi = edges[start], edges[stop]
            bounds = edges[start:stop+1]-lo
            xy = events['ys'][lo:hi].astype(np.int32)*256+events['xs'][lo:hi]
            for i,(a,b) in enumerate(zip(bounds,bounds[1:]),start):
                if i in frames and b-a>10:
                    loader.hot_idx[0] = i
                    loader.hot_events[0] = torch.from_numpy(hits.copy().reshape(256,256))
                    loader.batch_row[0] = i
                    s = loader[0]
                    gt = s['gtflow'].float().numpy()
                    mask = s['event_mask'][0].bool()
                    valid = mask.numpy() & np.isfinite(gt).all(0) & (np.linalg.norm(gt,axis=0)>0)
                    if valid.any() and float(s['dt_input'])>0 and float(s['dt_gt'])>0:
                        raw = loader.get_events(source,lo+a,lo+b)
                        xs,ys,t,p = loader.event_formatting(*raw)
                        assert len(t)==s['event_list'].shape[-1], (i,a,b,len(t),s['event_list'].shape)
                        voxel = (events_to_voxel(xs,ys,t,p,5,sensor_size=(256,256))*mask)[None].cuda()
                        batch = loader.custom_collate([s])
                        stack = model_input(batch,cfg['model'],torch.device('cuda'))
                        cnt = batch['event_cnt'].cuda()
                        scale = 128*float(s['dt_gt'])/float(s['dt_input'])
                        k = np.argmin(abs(ts-stamps[i]))
                        offset = 1000*(ts[k]-stamps[i])
                        z = left['depth_image_raw'][k,2:258,45:301]
                        if abs(offset)>30:
                            z = np.zeros_like(z)
                        for tag,net in models.items():
                            info = metrics(tag,net,stack,voxel,cnt,scale,gt,valid,z)
                            rows.append(dict(seq=seq,frame=i,sampled=int(i in base),extra=int(i in extra),
                                             offset_ms=offset,pixels=int(valid.sum()),**info))
                if b-a>10:
                    hits[np.unique(xy[a:b])] += 1
    source.close()
    print('done',seq,len(rows)//len(models))
    with (out/(seq+'.csv')).open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for r in rows for k in r)),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


with tempfile.TemporaryDirectory() as tmp:
    for seq in ['indoor_flying1','indoor_flying2','indoor_flying3','outdoor_day1']:
        check(seq, Path(tmp)/seq)
