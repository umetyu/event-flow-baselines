"""Select an illustrative dt1 interval among evenly spaced indoor_flying1 windows.
Run on Kuma in S25 code with EVFLOW_DATA set. Redirect stdout to representative.npz.
Only predictions from already selected minimum-training-loss weights are used.
"""
from pathlib import Path
from contextlib import redirect_stdout
import io, sys, yaml, torch, numpy as np
from configs.parser import YAMLParser
from dataloader.h5 import H5Loader, sum_surfaces
from dataloader.encodings import binary_search_array
from models.model import EVFlowNet
from utils.utils import model_input

def configuration(tag):
    path, = Path('configs/exp').glob(tag + '_*.yml')
    c = YAMLParser(str(path)).config
    for k,v in yaml.safe_load(Path('configs/exp/eval_mvsec_dt1.yml').read_text()).items():
        c.setdefault(k, {}).update(v)
    c['data']['path'] = YAMLParser.expand(c['data']['path'])
    return c

@torch.inference_mode()
def collect():
    torch.set_num_threads(1)
    root = Path.cwd().parents[1]
    runs = [('s5b_evflownet-voxel5','voxel',None), ('s7_evflownet-voxel5-aff1','aff','evflow-voxel-aff1-to200'),
            ('s17_01','ad','evflow-tied-20261226'), ('s10_07','multi','evflow-acc13-20261224'),
            ('s21_01','cnn','evflow-conv-oja-20261229')]
    targets = np.array([.7812351977743335,.9240912102270159,.8831744404170386,.8538783625853025,.8102329388232554])
    nets = {}
    for tag,key,group in runs:
        if key == 'voxel':
            base = Path.home()/'projects/event-flow-baselines'
            p, = (base/'mlruns').glob('*/bb57fd8f96c04b38a2aedb7875a026f2/artifacts/model/data/model.pth')
        else:
            base = root/group
            if key != 'aff':
                base, = (base/'runs').glob(tag+'_*')
            p, = (base/'mlruns').glob('*/*/artifacts/model/data/model.pth')
        m = configuration(tag)['model']
        net = EVFlowNet(m.copy()).eval()
        net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
        nets[key] = net,m
    loader = H5Loader(configuration('s7_evflownet-voxel5-aff1'), 5)
    f = loader.open_files[0]
    assert Path(f.filename).name == 'indoor_flying1_data.h5'
    stamps = np.array(loader.open_files_flowmaps[0].ts)
    t0 = f.attrs['t0']
    idxs = np.linspace(10,len(stamps)-3,72,dtype=int)
    hits = np.zeros(256*256,dtype=np.float32)
    last = 0
    scores = []
    best = None
    for idx in idxs:
        loader.batch_row[0] = int(idx)
        i0,i1 = loader.get_event_index(0,window=1)
        ts0 = f['events/ts'][last:i0+1]
        xy = f['events/ys'][last:i0].astype(np.int64)*256 + f['events/xs'][last:i0]
        bounds = [0]+[binary_search_array(ts0,t) for t in stamps[(0 if last==0 else prev)+1:idx]]+[i0-last]
        for start,end in zip(bounds,bounds[1:]):
            if end-start>10:
                hits[np.unique(xy[start:end])] += 1
        prev,last = idx,i0
        if i1-i0<2000: continue
        loader.hot_idx[0] = int(idx)
        loader.hot_events[0] = torch.from_numpy(hits.copy().reshape(256,256))
        sample = loader[0]
        mask = sample['event_mask'][0].bool()
        gt = sample['gtflow'].float()
        valid = mask & gt.isfinite().all(0) & (gt.norm(dim=0)>0)
        if valid.sum()<2000 or float(sample['dt_input'])<=0: continue
        xs,ys,ts,ps = loader.get_events(f,i0,i1)
        xs,ys,_,ps = loader.event_formatting(xs,ys,ts,ps)
        scale = 128*float(sample['dt_gt'])/float(sample['dt_input'])
        stack = sum_surfaces(xs,ys,ts,ps,(256,256),np.array([.005,.020,.080]),4)*mask
        out = dict(interval=stamps[idx:idx+2]-t0,valid=valid.numpy(),gt=gt.numpy(),events=sample['event_cnt'].numpy(),idx=idx)
        err = {}
        for key,(net,m) in nets.items():
            b = loader.custom_collate([sample])
            if m['encoding']=='ts':
                b['event_voxel'] = stack[-1:]
                b['ts_prefixes'] = stack[:-1].unsqueeze(0)
            est = net(model_input(b,m,'cpu'),b['event_cnt'])['flow'][-1][0]*scale
            assert torch.isfinite(est).all()
            out[key] = est.numpy()
            err[key] = float((gt-est).norm(dim=0)[valid].mean())
        v,a,d,m,h = err.values()
        rank = int(not (v<h<m<d<a))
        dist = float(np.sqrt(np.mean((np.array(list(err.values()))-targets)**2)))
        scores.append([idx,*out['interval'],int(valid.sum()),*err.values(),rank,dist])
        if best is None or (rank,dist)<best:
            best, winner = (rank,dist),out
            print('candidate',scores[-1],file=sys.stderr,flush=True)
    print('count',len(scores),'best',best,file=sys.stderr,flush=True)
    return dict(**winner, scores=np.array(scores))

if __name__=='__main__':
    with redirect_stdout(sys.stderr):
        data = collect()
    buf = io.BytesIO()
    np.savez_compressed(buf,**data)
    sys.stdout.buffer.write(buf.getvalue())
