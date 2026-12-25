from pathlib import Path
import csv,hashlib,gzip,json,numpy as np
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
files=list(Path('reads').glob('*.gz'))
assert len(files)==16
rows=[]
for path in sorted(files):
    d=json.loads(gzip.decompress(path.read_bytes()))
    t=d['trace']
    z=np.array(t['result']['logits'])
    b=np.array(d['batch'])
    np.testing.assert_array_equal(z,d['ref'])
    assert t['query_after_seal'] and t['result']['reads']
    assert (z[-1]>=0)==(b[-1]>=0)
    if len(b)>1:assert np.array_equal(z[:-1]>0,b[:-1]>0)
    rows.append((path.name,len(t['result']['reads']),abs(z[-len(b):]-b).max()))
print('16 exact single and decisions',sum(v<=1e-5 for _,_,v in rows),'within tolerance',max(v for _,_,v in rows))
with open('parity.csv','w') as f:
    w=csv.writer(f);w.writerow(['case','reads','gap']);w.writerows(rows)
base=Path('../decay')
refs=['bind_train.npz','lib.py','support.py','support_sealed.py','fit.py','update.py','match.py','head.py','BASELINE_MANIFEST.json','SHA256SUMS']+[f'{key}{s}.npz' for key in ['pos','local'] for s in (11,23,47)]
deps={str(base/k):sha(base/k) for k in refs if k!='fit.py'}
deps['../drift/SHA256SUMS']=sha(Path('../drift/SHA256SUMS'))
Path('BASELINE_MANIFEST.json').write_text(json.dumps(dict(base='3a671b4',files=deps),indent=2))
parts={k:json.loads(Path(k+'.log').read_text().splitlines()[-1]) for k in ['fit','test','sealed']}
total=sum(v['cpu'] for v in parts.values())
assert total+80<420
print(total,total+80)
Path('LEDGER.json').write_text(json.dumps(dict(process=parts,subtotal=total,reserve=80,ceiling=420,CPU_workers=1,threads=1,USD=0,GPU=False,state_B=43424,projection_B=2596*110*4,scope='Reserve includes startup, verification, scoring, K2, readout staging, packaging.'),indent=2))
with open(base/'TRACEABILITY.csv') as f:trace=list(csv.reader(f))
for r in trace[1:]:
    if r[3]:r[3]=' | '.join('../decay/'+v for v in r[3].split(' | '))
for i,g,s,path,note in [('E1','latent availability','PARTIAL','../drift/decompose.csv','diagnostic only'),('E2','suffix exchange','PASS','../drift/gain.csv','requires evaluator replay'),('E3','path intervention','PARTIAL','../drift/split.csv','interaction'),('K1','relative key gains','PASS','effects.csv','primary paired contrasts only'),('K1A','absolute old and latest','FAIL','metrics.csv','no old-key success'),('K2','routing','PARTIAL','paths.csv','exposed worlds'),('K-R','sealed reads','PASS','reads/','16 isolated sessions'),('K-B','batch tolerance','FAIL' if max(v for _,_,v in rows)>1e-5 else 'PASS','parity.csv','1e-5 abs')]:
    trace.append([i,g,s,path,note,''])
assert all(Path(v).exists() for r in trace[1:] for v in r[3].split(' | ') if v)
with open('TRACEABILITY.csv','w') as f:csv.writer(f).writerows(trace)
