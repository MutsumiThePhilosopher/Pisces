import csv,json,pathlib
P=pathlib.Path
h=P('../contrib/pisces-h01/experiments/h05/baselines/results')
j=lambda p:json.loads(p.read_text())
assert j(h/'manifest.json')['dataset_sha256']==j(P('replay/results/manifest.json'))['dataset_sha256']
rows=list(csv.DictReader((h/'accuracy_per_seed.csv').open()))
errors=[]
for r in rows:
    f=P('replay/results/'+r['kind']+'-s'+r['seed']+'.json')
    a=j(f)['results']['by_family'][r['family']]['controls'][r['control']]
    if a['accuracy']!=float(r['accuracy']): errors.append(r)
print('dataset hashes equal; published rows',len(rows),'accuracy mismatches',len(errors),errors[:2])
