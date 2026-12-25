"""Read the live Slurm IDs for these two runs only. No job changes."""
from pathlib import Path
import csv, subprocess, sys
root=Path(__file__).resolve().parent
def read(p):
    return p.read_text().strip() if p.exists() else ''
names=read(root/'code'/'separate2.txt').splitlines()
pairs=[(s,read(root/'runs'/s/'train.id'),read(root/'runs'/s/'eval.id')) for s in names]
ids=[id for _,t,e in pairs for id in (t,e) if id.isdigit()]
states={}
if ids:
    result=subprocess.check_output(['sacct','-nXP','-j',','.join(ids),'-o','JobIDRaw,State,Elapsed,ExitCode,NodeList'],universal_newlines=True)
    states={line.split('|')[0]:line.split('|')[1:] for line in result.splitlines() if line.strip()}
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow(['condition','run','train_job','dt1_job','train_state','eval_state','elapsed','node','epochs_done','train_sat99_pct','train_loss','last_od2','last_mvsec','metrics','results'])
for i,(s,t,e) in enumerate(pairs,1):
    tr,el,exitcode,node=states.get(t,['-']*4)
    ev=states.get(e,['-'])[0]
    fp=root/'metrics'/(s+'.csv')
    rows=list(csv.DictReader(read(fp).splitlines()))
    def last(key):return next((row.get(key) for row in reversed(rows) if row.get(key)),'')
    satrows=list(csv.DictReader(read(root/'metrics'/(s+'.tanh.csv')).splitlines()))
    sat=next((r.get('fraction99') for r in reversed(satrows) if r.get('split')=='train'),None)
    w.writerow([i,s,t,e,tr,ev,el,node,int(last('epoch'))+1 if last('epoch') else 0,round(100*float(sat),5) if sat else '',last('loss'),last('aee_od2_dt1'),last('aee_mvsec_dt1'),str(fp),str(root/'runs'/s/'results'/'runs.csv')])
