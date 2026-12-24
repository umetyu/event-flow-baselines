import pathlib, csv,statistics
root=pathlib.Path('work/pilot')
rows=[]
for kind in ('voxel5-vel','tsw20'):
 pair=[]
 for mode in ['base','dt']:
  report=next((root/(kind+'-'+mode)).glob('results/*/metrics_0.yml'))
  values={}
  for line in report.read_text().split('AEE:\n',1)[1].split('\n'):
   if not line.startswith(' '):break
   name,x=line.strip().split(': ')
   values[name]=float(x.strip("'"))
  assert len(values)==4
  values['sequence_mean']=statistics.mean(values.values())
  pair.append(values)
 for key in pair[0]:
  a,b=pair[0][key],pair[1][key]
  rows.append([kind,key,a,b,b-a])
  print(kind,key,round(a,3),round(b,3),round(b-a,3))
with open('outputs/pilot-only.csv','w') as f:
 w=csv.writer(f)
 w.writerow(['pilot_1epoch_base_channels8_batch2_seed0','MVSEC_center_65_maps','AEE_dt1_without_duration_px','AEE_dt1_with_duration_px','change_px'])
 w.writerows(rows)
