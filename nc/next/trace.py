import csv
from pathlib import Path
records=list(csv.DictReader(open('../frozen/TRACEABILITY.csv')))
for r in records:
    k=r['id']
    prefix='../frozen/' if k.startswith(('NC1-N','NC1-F')) else '../'
    if r['evidence']:r['evidence']=prefix+r['evidence']
    if k in ['N03','NC3-query']:
        r.update(NC_status='FAIL',evidence='effects.csv | hops/contrasts.csv | binding/effects.csv',scope_or_gap='No ≥5pp advantage over own zero and FF4')
    if k in ['N04','NC3-idle']:
        r.update(NC_status='FAIL',evidence='effects.csv | hops/contrasts.csv',scope_or_gap='No independent benefit across controls')
    if k in ['NC2','N01','PS-08']:
        r.update(NC_status='PARTIAL',evidence='metrics.csv | reads/',scope_or_gap='Three packages, one localization task, no natural semantic gate')
for k,test,status,where,note in [
 ('NC1-T','adjacent symbol recovery','PARTIAL','timing.csv | filler.log','successor not update semantics'),
 ('NC1-B','local counterhistory causal binding','FAIL','binding/metrics.csv','gate failed, public P0 schema only'),
 ('NC1-B2','edge auxiliary pressure','FAIL','binding/aux/effects.csv','frequency control and bystanders'),
 ('NC2-S','unseen OSS closed transfer','FAIL','metrics.csv','one task family, lexical encoder'),
 ('NC3-P','two-hop readout','FAIL','hops/contrasts.csv','not a private P0.22 score'),
 ('CTM','A40 archival depth','PARTIAL','depth.csv','archived flags checked, 0 whole items'),
 ('Restart','2+2 numerical parity','PASS','hops/restart.log','offline child process only'),
 ('P0-seal','single-case logits','PASS','reads/ | binding/reads/','24 samples, not the entire matrix')]:
    records.append(dict(id=k,requirement=test,NC_status=status,evidence=where,scope_or_gap=note,original_P0_status=''))
with open('TRACEABILITY.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=records[0]);w.writeheader();w.writerows(records)
