"""Select the first minimum of the 200 training losses, without consulting AEE."""
import csv
from pathlib import Path
from statistics import mean
import math
import sys

ROOT = Path(__file__).resolve().parents[1] / 'report_data'
SEQS = ('indoor_flying1', 'indoor_flying2', 'indoor_flying3', 'outdoor_day1')
VOXEL = 's5b_evflownet-voxel5_w1000_seed0'


def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def selected(history):
    losses = [float(r['loss']) for r in history]
    if [int(r['epoch']) for r in history] != list(range(len(history))) or not all(map(math.isfinite, losses)):
        raise ValueError('Invalid training loss history')
    if len(history) > 200:
        raise ValueError('Expected at most 200 epochs')
    if len(history) != 200:
        return None
    return history[losses.index(min(losses))]


def summary(name, history, score, extra=None):
    row = selected(history)
    out = dict(run=name, epochs_done=len(history), min_epoch='', min_train_loss='',
               od2_dt1='', mvsec_dt1='', **dict.fromkeys(SEQS, ''), source='training',
               job_id='', epoch200_mvsec_dt1=score.get('epoch200_mvsec_dt1', ''))
    if not row:
        return out
    epoch = int(row['epoch']) + 1
    out.update(min_epoch=epoch, min_train_loss=row['loss'], od2_dt1=row.get('aee_od2_dt1',''),
               source='pending')
    if extra:
        if (extra['run'] != name or int(extra['epoch']) != epoch or
                float(extra['loss']) != float(row['loss'])):
            raise ValueError('Mismatched minimum for '+name)
        source, data = 'min_loss_eval', extra
        out['job_id'] = extra['job_id']
    elif score['eval_mean'] and score['eval_checkpoint'] == 'min_train_loss':
        source, data = 'existing_min_loss_eval', score
    elif epoch == 200 and score['eval_mean'] and score['eval_checkpoint'] == 'epoch_0199':
        source, data = 'minimum_at_epoch_200', score
    elif row.get('aee_mvsec_dt1') not in (None, ''):
        aee = float(row['aee_mvsec_dt1'])
        if not math.isfinite(aee) or aee < 0:
            raise ValueError('Invalid logged AEE for '+name)
        out.update(source='same_epoch_log', mvsec_dt1=row['aee_mvsec_dt1'])
        return out
    else:
        return out
    values = [float(data[k]) for k in SEQS]
    if not all(math.isfinite(x) and x>=0 for x in values):
        raise ValueError('Invalid sequence AEE for '+name)
    avg = mean(values)
    for value in [data.get('mean'), data.get('eval_mean'), row.get('aee_mvsec_dt1')]:
        if value not in (None, '') and not math.isclose(float(value), avg, abs_tol=1e-6):
            raise ValueError('Conflicting AEE for '+name)
    out.update(source=source, mvsec_dt1=avg, **dict(zip(SEQS, values)))
    return out


def voxel():
    records = [r for r in read(ROOT/'runs.csv') if r['run']==VOXEL]
    scores = {r['sequence'].removesuffix('_data'):float(r['value']) for r in records
              if r['suite']=='MVSEC_dt1' and r['metric']=='AEE'}
    history = read(ROOT/'metrics'/(VOXEL+'.csv'))
    losses = [float(r['value']) for r in records if r['metric']=='best_loss']
    assert losses == [float(selected(history)['loss'])]
    for r in read(ROOT/'checkpoint_aee.csv'):
        if r['run']==VOXEL:
            history[int(r['epoch'])].update(aee_od2_dt1=r['aee_od2_dt1'],aee_mvsec_dt1=r['aee_mvsec_dt1'])
    return summary(VOXEL,history,dict(scores,eval_checkpoint='min_train_loss',
        eval_mean=mean(scores.values()),epoch200_mvsec_dt1=history[-1]['aee_mvsec_dt1']))


def build(base):
    evidence = base/'metrics'/'minloss-eval.csv'
    records = read(evidence) if evidence.exists() else []
    extra = {r['run']:r for r in records}
    assert len(extra)==len(records)
    rows = [voxel()]
    best = {r['run']:float(r['value']) for r in read(base/'evaluation.csv')
            if r['suite']=='train' and r['metric']=='best_loss'}
    for s in read(base/'scores.csv'):
        n = s['run']
        history = read(base/'metrics'/(n+'.csv')) if int(s['epochs_done']) else []
        assert len(history)==int(s['epochs_done'])
        row = summary(n,history,s,extra.pop(n,None))
        if n in best and row['min_epoch']:
            assert best[n]==float(row['min_train_loss']), n
        rows.append(row)
    assert not extra
    dest = base/'min_loss.csv'
    old = ROOT/'kuma'/'min_loss.csv'
    if old.exists():
        new = {r['run']:r for r in rows}
        for r in read(old):
            if r['mvsec_dt1'] and new[r['run']]['mvsec_dt1']=='':
                raise ValueError('Missing prior result for '+r['run'])
    with dest.open('w',newline='') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print('Min-loss MVSEC dt1:',sum(r['mvsec_dt1']!='' for r in rows),'/',len(rows))
    return rows


if __name__=='__main__':
    build(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'kuma')
