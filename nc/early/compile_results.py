import hashlib,csv,json
from pathlib import Path
import numpy as np
refs=[Path('../keyfit/SHA256SUMS'),Path('../decay/lib.py'),Path('../frozen/common.py'),Path('../frozen/core.py'),Path('../decay/BASELINE_MANIFEST.json')]
Path('BASELINE_MANIFEST.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in refs},indent=2))
k=json.loads(Path('../keyfit/LEDGER.json').read_text())
d=json.loads(Path('../decay/LEDGER.json').read_text())
e=json.loads(Path('../drift/LEDGER.json').read_text())
r={name:json.loads(Path(name+'.log').read_text().splitlines()[-1]) for name in ['train','test']}
cpu=sum(m['cpu'] for m in r.values())
assert cpu<105 and k['subtotal']+cpu+80<420
total=d['accounted']+e['sampled_s']+e['reserve_s']+k['subtotal']+cpu+80
Path('LEDGER.json').write_text(json.dumps(dict(early=r,early_cpu=cpu,K_total_including_early=k['subtotal']+cpu+80,K_cap=420,D_E_K_combined_incl_reserves=total,all_local_incl_prior_reserves=d['prior_accounted']+total,USD=0,GPU=False),indent=2))
print(cpu,total)
with open('../keyfit/TRACEABILITY.csv') as f:rows=list(csv.reader(f))
for a in rows[1:]:
    if a[3]:a[3]=' | '.join('../keyfit/'+k for k in a[3].split(' | '))
for a in csv.DictReader(open('effects.csv')):
    if a['primary']=='True':
        status='PASS' if float(a['gain'])>=.05 and float(a['lo'])>0 else 'FAIL'
        rows.append(['K3-'+a['suffix'],'full state early bit advantage',status,'effects.csv','position only, not retrieval',''])
assert all(Path(v).exists() for a in rows[1:] for v in a[3].split(' | ') if v)
with open('TRACEABILITY.csv','w') as f:csv.writer(f).writerows(rows)
with np.load('pred.npz') as f:
    for r in csv.DictReader(open('scores.csv')):
        out=f[r['component']+r['suffix']]
        z=np.split(out,2,1)[int(r['arm']=='rolled')]
        ok=((z>0)==f['y']).reshape(-1,2,18).all(2)
        assert ok.mean()==float(r['exact']) and (ok[::2]&ok[1::2]).mean()==float(r['both'])
print('all exact and paired scores pass')
