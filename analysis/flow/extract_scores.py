import os,csv,sys
from pathlib import Path
R,D,Q=map(Path,(os.environ['R'],os.environ['D'],os.environ['Q']))
rows=[]
def add(src,run):
 rr=[r for r in csv.DictReader(src.open()) if r['run']==run]
 a=[r for r in rr if r['metric']=='epochs' and r['suite']=='train']
 assert len(a)==1 and int(float(a[0]['value']))==200,(run,a)
 b=[r for r in rr if r['metric']=='AEE' and r['suite']=='MVSEC_dt1']
 assert len(b)==4 and len(set(i['sequence'] for i in b))==4
 for r in b:
  r['epochs']=200
  r['checkpoint']='minimum training loss'
  rows.append(r)
for name in ['s5b_evflownet-voxel5_w1000_seed0','s6_gru-evflownet-voxel5-lr5e-05_w1000_seed0']:
 add(Q/'report_data/runs.csv',name)
for row in (R/'manifest.tsv').read_text().splitlines():
 n,rid,ep=row.split()
 if n.startswith('s9'):continue
 add((D/'fresh' if rid=='-' else R/'runs')/n/'results/runs.csv',n)
add(D/'voxel-results/runs.csv','s7_evflownet-voxel5-aff1_w1000_seed0')
assert len(rows)==48
w=csv.DictWriter(sys.stdout,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
