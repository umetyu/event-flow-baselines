"""Run in the directory with windows.csv. Print mean percentages by sequence and overall."""
import csv
from collections import defaultdict
import statistics
import sys

groups = defaultdict(list)
with open('windows.csv') as f:
    for row in csv.DictReader(f):
        size = [float(row[k]) for k in ('abs_5_20', 'abs_5_80', 'abs_20_80')]
        shares = [100 * value / sum(size) for value in size]
        a, b, c = shares
        groups[row['sequence']].append(shares + [(a+b)/2, (a+c)/2, (b+c)/2])

assert len(groups) == 4 and all(len(items) == 32 for items in groups.values())
groups['mean'] = [row for group in groups.values() for row in group]
writer = csv.writer(sys.stdout, lineterminator='\n')
writer.writerow(['sequence', 'windows', 'pair_5_20_pct', 'pair_5_80_pct', 'pair_20_80_pct',
                 'split_5_pct', 'split_20_pct', 'split_80_pct', 'largest_pair_20_80_count'])
for key, windows in groups.items():
    writer.writerow([key, len(windows), *[round(statistics.mean(v), 5) for v in zip(*windows)],
                     sum(w[2] > max(w[:2]) for w in windows)])
