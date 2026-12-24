from pathlib import Path
import yaml
root=Path('../pilot').resolve()
files=sorted((Path.home()/'Downloads/training').glob('*.h5'))
for i in (0,35,70,105):
 f=files[i]; dest=root/'training'/f.name
 if not dest.exists():dest.symlink_to(f)
 print(f.name)
for kind in ('voxel5-vel','tsw20'):
 for dt in (True,False):
  run=kind+('-dt' if dt else '-base')
  p=next(Path('configs/exp').glob(f's8_evflownet-{kind}-dt_w*.yml'))
  cfg=yaml.safe_load(p.read_text())
  cfg['experiment']='pilot'
  cfg['model']['base_num_channels']=8
  if not dt:cfg['model'].pop('input_dt_ref')
  cfg['loader'].update(n_epochs=1,batch_size=2)
  for key in ['validation_extra','checkpoints','collapse']:cfg.pop(key,None)
  cfg['vis']['verbose']=True
  (root/(run+'.yml')).write_text(yaml.safe_dump(cfg))
