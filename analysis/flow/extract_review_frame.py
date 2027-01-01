"""Predict the report's preselected MVSEC dt1 interval. Run in S23 with EVFLOW_DATA set."""
from pathlib import Path
import io, sys, os, yaml, torch, numpy as np
from contextlib import redirect_stdout
from configs.parser import YAMLParser
from dataloader.h5 import H5Loader, sum_surfaces
from dataloader.encodings import binary_search_array
from models.model import EVFlowNet
from utils.utils import model_input

def configuration(tag):
    path, = Path('configs/exp').glob(tag + '_*.yml')
    c = YAMLParser(str(path)).config
    for k, v in yaml.safe_load(Path('configs/exp/eval_mvsec_dt1.yml').read_text()).items():
        c.setdefault(k, {}).update(v)
    c['data']['path'] = YAMLParser.expand(c['data']['path'])
    return c

@torch.inference_mode()
def example():
    root = Path.cwd().parents[1]
    loader = H5Loader(configuration('s7_evflownet-voxel5-aff1'), 5)
    f = loader.open_files[0]
    assert Path(f.filename).name == 'indoor_flying1_data.h5'
    t0 = f.attrs['t0']
    stamps = np.array(loader.open_files_flowmaps[0].ts) - t0
    idx = int(np.argmin(abs(stamps - 31.532594919204712)))
    loader.batch_row[0] = idx
    i0, i1 = loader.get_event_index(0, window=1)
    prev = f['events/ts'][:i0+1]
    bounds = [binary_search_array(prev, t0+t) for t in stamps[:idx+1]]
    bounds[-1] = i0
    xy = f['events/ys'][:i0].astype(np.int64)*256 + f['events/xs'][:i0]
    hits = np.zeros(256*256, dtype=np.float32)
    for start, end in zip(bounds, bounds[1:]):
        if end-start > 10:
            hits[np.unique(xy[start:end])] += 1
    loader.hot_idx[0] = idx
    loader.hot_events[0] = torch.from_numpy(hits.reshape(256,256))
    sample = loader[0]
    xs, ys, ts, ps = loader.get_events(f, i0, i1)
    xs, ys, _, ps = loader.event_formatting(xs, ys, ts, ps)
    mask = sample['event_mask'][0].bool()
    gt = sample['gtflow'].float()
    valid = mask & gt.isfinite().all(0) & (gt.norm(dim=0)>0)
    scale = 128*float(sample['dt_gt'])/float(sample['dt_input'])
    stack = sum_surfaces(xs, ys, ts, ps, (256,256), np.array([.005,.020,.080]), 4)*mask
    out = dict(interval=stamps[idx:idx+2], valid=valid.numpy(), gt=gt.numpy())
    for tag,key,group in [('s7_evflownet-voxel5-aff1','aff','evflow-voxel-aff1-to200'),
                         ('s17_01','ad','evflow-tied-20261226'),
                         ('s10_07','multi','evflow-acc13-20261224'),
                         ('s10_09','miconi','evflow-acc13-20261224'),
                         ('s21_01','cnn','evflow-conv-oja-20261229')]:
        base = root/group
        if key != 'aff':
            base, = (base/'runs').glob(tag+'_*')
        p, = (base/'mlruns').glob('*/*/artifacts/model/data/model.pth')
        m = configuration(tag)['model']
        net = EVFlowNet(m.copy()).eval()
        net.load_state_dict(torch.load(p,map_location='cpu',weights_only=True))
        b = loader.custom_collate([sample])
        if m['encoding']=='ts':
            b['event_voxel'] = stack[-1:]
            b['ts_prefixes'] = stack[:-1].unsqueeze(0)
        result = net(model_input(b,m,'cpu'),b['event_cnt'])
        est = result['flow'][-1][0]*scale
        assert torch.isfinite(est).all()
        out[key]=est.numpy()
        print(tag,int(valid.sum()),float((gt-est).norm(dim=0)[valid].mean()),flush=True)
    return out

if __name__ == '__main__':
    with redirect_stdout(sys.stderr):
        out = example()
    buf = io.BytesIO()
    np.savez_compressed(buf,**out)
    sys.stdout.buffer.write(buf.getvalue())
