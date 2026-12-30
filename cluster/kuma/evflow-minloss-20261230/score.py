"""Evaluate only the original lowest-training-loss weights from one completed run."""
import csv
import math
import os
from pathlib import Path
import runpy
import statistics
import sys

HERE = Path(__file__).resolve().parent
FIELDS = ['indoor_flying1', 'indoor_flying2', 'indoor_flying3', 'outdoor_day1']


def source(line, allow_training=False):
    tag, group, name, job = line.split()
    folder = HERE.parent / group
    run = folder / 'runs' / name
    assert name.startswith(tag+'_') and (run/'train.id').read_text().strip() == job
    with (folder/'metrics'/(name+'.csv')).open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 200 or (allow_training and tag == 's21_01' and 0 < len(rows) < 200)
    assert [int(r['epoch']) for r in rows] == list(range(len(rows)))
    (weight,) = (run/'mlruns').glob('*/*/artifacts/model/data/model.pth')
    assert weight.stat().st_size > 0
    rec = weight.parents[3]
    assert (rec/'tags/mlflow.runName').read_text().strip() == name
    history = {}
    for record in (rec/'metrics/loss').read_text().splitlines():
        _, v, i = record.split()
        history[int(i)] = float(v)
    for i,r in enumerate(rows):
        assert math.isfinite(float(r['loss'])) and math.isclose(history[i], float(r['loss']),abs_tol=1e-10)
    best = min(rows, key=lambda r:float(r['loss']))
    print(tag, len(rows), 'min_epoch',int(best['epoch'])+1,'loss',best['loss'], flush=True)
    return tag, name, folder, run, rec, weight, best


def score(line):
    import yaml
    tag,name,folder,run,rec,weight,best = source(line)
    dest = HERE/'results'/tag
    dest.mkdir(parents=True,exist_ok=True)
    done = dest/'score.csv'
    if done.exists():
        print('Already evaluated',tag)
        return
    if int(best['epoch']) == 199:
        print('Reuse epoch 200 evaluation',tag)
        return
    code = folder/'code'
    os.chdir(code)
    sys.path.insert(0,str(code))
    import mlflow
    from utils import mlflow as log
    from utils.utils import resolve_tracking_uri, find_model_file
    mlflow.set_tracking_uri(resolve_tracking_uri(str(run/'mlruns')))
    assert Path(find_model_file(rec.name)).samefile(weight)
    assert not os.getenv('EVFLOW_CHECKPOINT') and not os.getenv('EVFLOW_DUMP')
    # Keep eval/metrics YAML locally. Do not log over existing MLflow artifacts.
    log._log_artifact = lambda *_: None
    out = dest/os.environ['SLURM_JOB_ID']
    out.mkdir(exist_ok=False)
    sys.argv = ['eval_flow.py',rec.name,'--config','configs/exp/eval_mvsec_dt1.yml',
                '--path_mlflow',str(run/'mlruns'),'--path_results',str(out)+'/']
    runpy.run_path('eval_flow.py',run_name='__main__')
    cfg = yaml.safe_load((out/rec.name/'eval_0.yml').read_text())
    assert cfg['data']['mode']=='gtflow_dt1' and cfg['data']['window']==1
    assert not cfg['metrics'].get('checkpoint') and cfg['metrics'].get('stride',1)==1
    raw = yaml.safe_load((out/rec.name/'metrics_0.yml').read_text())['AEE']
    values = {Path(k).stem.removesuffix('_data'):float(v) for k,v in raw.items()}
    assert len(raw)==4 and set(values)==set(FIELDS)
    assert all(math.isfinite(x) and x>=0 for x in values.values())
    row = dict(run=name,epoch=int(best['epoch'])+1,loss=best['loss'],
               **{k:values[k] for k in FIELDS},mean=statistics.mean(values.values()),
               job_id=os.environ['SLURM_JOB_ID'])
    tmp = out/'score.tmp'
    with tmp.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(row),lineterminator='\n')
        writer.writeheader()
        writer.writerow(row)
    tmp.replace(done)
    print('MINLOSS_OK',tag,row['epoch'],row['mean'])


if __name__=='__main__':
    lines=(HERE/'runs.tsv').read_text().splitlines()
    if sys.argv[1]=='check':
        for line in lines:
            source(line,True)
    else:
        score(lines[int(sys.argv[1])])
