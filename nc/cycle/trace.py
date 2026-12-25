import csv
from pathlib import Path
with open('../next/TRACEABILITY.csv') as f:
    records=list(csv.reader(f))
for row in records[1:]:
    if row[3]:row[3]=' | '.join('../next/'+v for v in row[3].split(' | '))
for item in [
('NC1-C','legal ring binding','FAIL','metrics.csv | nonlast.csv','both and nonlast below gate'),
('NC1-C3','long interference','FAIL','span.csv','regression, 16 paired worlds only'),
('NC3-C2','tied over same compute','FAIL','fixed_effects.csv','does not beat U'),
('NC3-C2-depth','fixed vs variable schedule','PASS','fixed_effects.csv','relative contrast only, changed pairs in both cohorts'),
('NC3-C3','cutpoint causal fork','PARTIAL','fork_freeze.csv','post-query, not idle'),
('NC2-CPython','source-free localization','FAIL','oss_scores.csv','lexical only, not official benchmark'),
('NC3-CPython','silent advance','FAIL','oss_effects.csv','no reliable five point gain'),
('C-restores','36 sampled closed restores','PASS','reads/ | reads2/','finite example set, not full cohort'),
('NC1-N32b','formatted native interference','FAIL','pad.csv | density.csv','same exposed worlds, length controls'),
('NC1-N32','native interference','FAIL','native.csv','16 pairs only, single frozen trajectory')]:
    records.append([*item,''])
with open('TRACEABILITY.csv','w') as f:csv.writer(f).writerows(records)
print('missing inherited paths',[(row[0],p) for row in records[1:] for p in row[3].split(' | ') if p and not Path(p).exists()])
