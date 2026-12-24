import os,sys,shutil,zipfile,pickletools,csv,tempfile,yaml,math
from pathlib import Path
from tools.export_report_data import export_metrics
root=Path(os.environ["R"])
names=["s9_evflownet-tsvm-hebb_w1000_seed0","s9_evflownet-tsvm-hebb-temporal_w1000_seed0","s9_evflownet-tsvm-hebb-spatial_w1000_seed0","s6_evflownet-tsvm_w1000_seed0","s6_evflownet-tsv5_w1000_seed0","s6_evflownet-tsv80_w1000_seed0","s6_evflownet-tsv20_w1000_seed0","s6_gru-evflownet-tsvm-lr5e-05_w1000_seed0","s6_gru-evflownet-tsv5-lr5e-05_w1000_seed0","s6_gru-evflownet-tsv20-lr5e-05_w1000_seed0","s6_gru-evflownet-tsv80-lr5e-05_w1000_seed0","s7_evflownet-tsv5-aff1_w1000_seed0"]
expected=[42,2,2,24,25,25,128,0,0,0,0,0]
assert not root.exists()
srcs={}
for p in Path('mlruns').glob('[0-9]*/*/tags/mlflow.runName'):
    n=p.read_text().strip()
    if n in names and (p.parents[1]/'metrics/loss').exists():
        assert n not in srcs
        srcs[n]=p.parents[1]
with tempfile.TemporaryDirectory(dir=root.parent,prefix='.stage-kuma-') as tmp:
    stage=Path(tmp)
    for sub in ['logs','metrics','runs','configs']: (stage/sub).mkdir()
    rows=[]
    for i,(n,done) in enumerate(zip(names,expected)):
        print('Check',n,flush=True)
        cfg=yaml.safe_load(Path('configs/exp',n+'.yml').read_text())
        m=cfg['model']
        assert m['name']==('RecEVFlowNet' if 7<=i<=10 else 'EVFlowNet') and m['encoding']=='ts' and m['ts_memory'] is False
        assert not m.get('flow_dt_ref') and not m.get('input_dt_ref') and cfg['loader']['seed']==0 and cfg['data']['window']==1000
        assert cfg['optimizer']['lr']==(5e-5 if 7<=i<=10 else 0.0002)
        assert m['ts_taus']==[[.005,.02,.08],[.005,.02,.08],[.005,.02,.08],[.005,.02,.08],[.005],[.08],[.02],[.005,.02,.08],[.005],[.02],[.08],[.005]][i]
        assert (m.get('flow_head')=='affine')==(i==11)
        if i==11:assert m['affine_k']==1
        if i<3:assert m['hebbian'].get('mode','spatiotemporal')==['spatiotemporal','temporal','spatial'][i]
        else: assert 'hebbian' not in m
        assert set(cfg['epoch_aee'])=={'aee_od2_dt1','aee_mvsec_dt1'}
        assert cfg['epoch_aee_steps']['aee_mvsec_dt1']==[0,1,2,3,4,9,19,49,99,149,199]
        cfg['loader']['n_epochs']=200
        (stage/'configs'/(n+'.yml')).write_text(yaml.safe_dump(cfg,sort_keys=False))
        run=stage/'runs'/n
        run.mkdir()
        (run/'results').mkdir()
        src=srcs[n]
        assert (src/'artifacts/checkpoints/last_state.pth').is_file()==bool(done)
        rid='-'
        if done:
            rid=src.name
            dest=run/src
            dest.mkdir(parents=True)
            for sub in ['tags','params']:shutil.copytree(src/sub,dest/sub)
            (dest/'metrics').mkdir()
            for f in (src/'metrics').iterdir():
                assert f.is_file()
                lines=[l for l in f.read_text().splitlines() if l.strip() and int(l.split()[2])<done]
                if not lines:continue
                if f.name=='loss':
                    assert [int(l.split()[2]) for l in lines]==list(range(done))
                    losses=[float(l.split()[1]) for l in lines]
                    assert all(math.isfinite(x) for x in losses)
                (dest/'metrics'/f.name).write_text('\n'.join(lines)+'\n')
            for old,new,key,target in [(src.parent,dest.parent,'artifact_location',dest.parent),(src,dest,'artifact_uri',dest/'artifacts')]:
                meta=yaml.safe_load((old/'meta.yaml').read_text())
                meta[key]=(root/target.relative_to(stage)).as_uri()
                (new/'meta.yaml').write_text(yaml.safe_dump(meta))
            for file in ['checkpoints/last_state.pth','model/data/model.pth']:
                source=src/'artifacts'/file
                out=dest/'artifacts'/file
                out.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(source,out)
                with zipfile.ZipFile(out) as z:
                    assert z.testzip() is None
                    if file.startswith('checkpoints'):
                        ops=pickletools.genops(z.read(next(k for k in z.namelist() if k.endswith('data.pkl'))))
                        next(k for op,v,k in ops if v=='epoch')
                        assert next(v for op,v,k in ops if op.name.startswith('BININT'))+1==done
                        next(k for op,v,k in ops if v=='best_loss')
                        assert next(v for op,v,k in ops if op.name=='BINFLOAT')==min(losses)
                    else:
                        assert source.stat().st_mtime<=(src/'artifacts/checkpoints/last_state.pth').stat().st_mtime
            assert export_metrics(str(dest),n,str(stage/'metrics'))==done
            history=list(csv.DictReader(open(stage/'metrics'/(n+'.csv'))))
            assert [int(x['epoch']) for x in history]==list(range(done))
            if i==6:assert all(not x['aee_od2_dt1'] and not x['aee_mvsec_dt1'] for x in history[:100])
        rows.append([n,rid,str(done)])
    (stage/'manifest.tsv').write_text(''.join('\t'.join(row)+'\n' for row in rows))
    stage.rename(root)
print('Ready:',root)

