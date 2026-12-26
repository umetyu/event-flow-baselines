"""Report only AEE pairs observed at the same completed epoch on the same split."""
import csv
import sys
from pathlib import Path


def compare(base):
    with (base/'scores.csv').open() as stream:
        names = {r['run'][:6]:r['run'] for r in csv.DictReader(stream)
                 if r['run'].startswith(('s10_', 's14_', 's15_'))}
    values = {}
    for tag, name in names.items():
        file = base/'metrics'/(name+'.csv')
        if not file.exists():
            continue
        with file.open() as stream:
            values[tag] = {int(r['epoch'])+1:r for r in csv.DictReader(stream)}
    with (base/'matched.csv').open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(['model','reference','epoch','split','aee_px','reference_px','reduction_pct'])
        for tag in sorted(values):
            i = int(tag[-2:])
            if tag.startswith('s14_'):
                refs = ['s10_07','s10_09','s14_01','s14_02','s14_03']
            elif tag.startswith('s15_'):
                refs = ['s10_13','s15_01','s15_02'] if i <= 3 else ['s10_04','s15_04','s15_05']
            else:
                continue
            for ref in refs:
                if ref >= tag or ref not in values:
                    continue
                for epoch in sorted(values[tag].keys() & values[ref].keys()):
                    for split in ['od2_dt1', 'mvsec_dt1']:
                        a, b = (values[k][epoch]['aee_'+split] for k in (tag,ref))
                        if a and b and float(b)>0:
                            writer.writerow([names[tag],names[ref],epoch,split,a,b,100*(1-float(a)/float(b))])


if __name__ == '__main__':
    compare(Path(sys.argv[1]))
