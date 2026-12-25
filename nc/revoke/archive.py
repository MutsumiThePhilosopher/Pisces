import csv,json,hashlib
from pathlib import Path
def write(name,obj):Path(name+'.json').write_text(json.dumps(obj,indent=2)+'\n')
logs='micro dev train test residue sealed paths calibration transfer outside nuisance corrected'.split()
samples={k:json.loads(Path(k+'.log').read_text().splitlines()[-1]) for k in logs}
total=sum(v['cpu'] for v in samples.values())
assert total+125<640
write('LEDGER',dict(samples=samples,metered_s=total,overhead_reserve_s=125,charged_s=total+125,local_including_reserves_s=json.load(open('../bank/LEDGER.json'))['local_including_reserves_s']+total+125,cap_s=640,disk_cap_MiB=180,aggregate_rss_cap_MiB=2048,threads=1,USD=0,GPU=False,state_B=43424,scope='Process CPU through meter. Sealed includes children. RSS per-process max. Startup, scoring, review checks, verification and archive within reserve, not directly timed.'))
files=json.load(open('../bank/BASELINE_MANIFEST.json'))['files']
for k in ['../bank/SHA256SUMS','../bank/BASELINE_MANIFEST.json','../decay/SHA256SUMS','../decay/bind_eval.npz','../decay/update.npz','../decay/support.npz']:
    files[k]=''
for folder in ['../decay','../../contrib/pisces-h01/experiments/h05/harness']:
    for p in Path(folder).glob('*.py'):files[str(p)]=''
for p,h in files.items():
    actual=hashlib.sha256(Path(p).read_bytes()).hexdigest()
    assert not h or h==actual
    files[p]=actual
write('BASELINE_MANIFEST',dict(base='2641c6651eec0a7b5d5d1c51ff682737efca2f7d',files=files,private_sha256='cff9b51f276552d2828b4ab0de844a04ce080d13548e8847f4877fd344cf1e83',rights='Local research only, raw A40 excluded',data=dict(dev=47700000,train=47800000,heads=[11,23,47],R1=json.load(open('reveal.json')),R4=json.load(open('R4reveal.json')),R5train=48200000,R6dev=48210000)))
rows=list(csv.reader(open('../bank/TRACEABILITY.csv')))
for row in rows[1:]:
    if row[3]:row[3]='../bank/'+row[3]
with open('TRACEABILITY.csv','w') as file:
    wr=csv.writer(file);wr.writerows(rows)
    for row in csv.reader(open('scope.csv')):wr.writerow(row+[''])
