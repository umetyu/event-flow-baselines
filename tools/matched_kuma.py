"""Report only AEE pairs observed at the same completed epoch on the same split."""
import csv
import sys
from pathlib import Path


def compare(base):
    with (base/'scores.csv').open() as stream:
        names = {r['run'][:6]:r['run'] for r in csv.DictReader(stream)
                 if r['run'].startswith(('s10_', 's14_', 's15_', 's16_', 's17_', 's18_', 's19_', 's20_', 's21_', 's22_', 's23_', 's24_', 's25_', 's26_'))}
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
            elif tag.startswith('s26_'):
                refs = ['s21_01'] if i <= 3 else ['s17_01']
            elif tag.startswith('s25_'):
                refs = ['s23_02', 's24_01']
            elif tag.startswith('s24_'):
                refs = ['s23_02'] if i == 1 else ['s23_03']
            elif tag.startswith('s23_'):
                refs = {1: ['s21_01'], 2: ['s21_01', 's23_01'], 3: ['s10_09', 's23_02'],
                        4: ['s10_07', 's23_01'], 5: ['s10_07', 's23_02', 's23_03', 's23_04']}[i]
            elif tag.startswith('s22_'):
                refs = ['s21_01', 's14_03', 's14_04', 's10_07']
            elif tag.startswith('s21_'):
                refs = ['s14_04', 's14_02']
            elif tag.startswith('s20_'):
                refs = ['s14_02']
            elif tag.startswith('s19_'):
                refs = ['s14_04', 's14_02']
            elif tag.startswith('s18_'):
                refs = ['s17_01', 's15_02'] if i == 1 else ['s17_02', 's15_05']
            elif tag.startswith('s17_'):
                refs = ['s15_02', 's10_13'] if i == 1 else ['s15_05', 's10_04']
            elif tag.startswith('s16_'):
                refs = ['s14_03']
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
                    if epoch >= 5:
                        # Trailing validation mean only when all five epochs are paired.
                        avgs = []
                        for key in (tag, ref):
                            window = [values[key].get(e, {}).get('aee_od2_dt1') for e in range(epoch-4,epoch+1)]
                            if all(window):
                                avgs.append(sum(map(float,window))/5)
                        if len(avgs) == 2 and avgs[1] > 0:
                            a, b = avgs
                            writer.writerow([names[tag],names[ref],epoch,'od2_dt1_mean5',a,b,100*(1-a/b)])


if __name__ == '__main__':
    compare(Path(sys.argv[1]))
