from pathlib import Path
import json,csv,hashlib,ast
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def cost(k):
    return json.loads(Path(k+'.log').read_text().splitlines()[-1])
process={k:cost(k) for k in ['micro','train','predict','path','fixed']}
total=sum(k['cpu'] for k in process.values())
assert total+100<=570
prior=json.loads(Path('../early/LEDGER.json').read_text())['all_local_incl_prior_reserves']
ledger=dict(samples=process,sampled_s=total,reserve_s=100,accounted_s=total+100,prior_s=prior,local_including_reserves_s=prior+total+100,cap_s=570,disk_cap_MiB=180,aggregate_rss_cap_MiB=2048,threads=1,USD=0,GPU=False,state_B=43424,scope='sampled process CPU through last meter. Startup, scoring, verification, packaging and setup covered by reserve. Single numerical experiment at a time.')
Path('LEDGER.json').write_text(json.dumps(ledger,indent=2))
print(ledger)
refs=[Path('../decay/lib.py'),Path('../frozen/core.py'),Path('../frozen/common.py'),Path('../early/SHA256SUMS'),Path('../early/BASELINE_MANIFEST.json'),Path('../ENV.lock'),Path('../deps.json')]
refs+=list(Path('../decay').glob('local??.npz'))+list(Path('../decay').glob('pos??.npz'))+[Path('../decay/bind_train.npz'),Path('../keyfit/fit.npz'),Path('../keyfit/evaluate_key.py'),Path('../keyfit/fit.py'),Path('../decay/support.py'),Path('../decay/update.py'),Path('../decay/match.py')]
manifest=dict(base='7e317d0fce86d76a5658676aac030e278db4f587',files={str(p):sha(p) for p in refs},data=dict(train=47400000,micro=47300000,blind=json.loads(Path('reveal.json').read_text()),bootstrap=710),source='prior private frozen 200000 tensors via ../frozen/common.py, CPU-only',rights='Local research only. No raw private weights distributed.')
Path('BASELINE_MANIFEST.json').write_text(json.dumps(manifest,indent=2))
calls={}
for p in list(Path('.').glob('*.py'))+refs[:3]:
    calls[str(p)]={f'{n.name}@{n.lineno}':sorted({ast.unparse(t.func) for t in ast.walk(n) if isinstance(t,ast.Call)}) for n in ast.walk(ast.parse(p.read_text())) if isinstance(n,ast.FunctionDef)}
Path('calls.json').write_text(json.dumps(calls,indent=2))
with open('../early/TRACEABILITY.csv') as f:rows=list(csv.reader(f))
for r in rows[1:]:
    if r[3]:r[3]=' | '.join('../early/'+v for v in r[3].split(' | '))
for i,g,s,p,note in [('B1-early','protect old values','FAIL','effects.csv','below five points in both cuts'),('B1-new','preserve new probe relative','PASS','effects.csv','paired nondegradation only'),('B1-binding','native both ends','FAIL','scores.csv','no early exact'),('B2','B path localization','PARTIAL','path_effects.csv','hybrid state'),('B3','crossed readout decomposition','PARTIAL','cross.csv','post-hoc')]:
    rows.append([i,g,s,p,note,''])
rows.extend([['B4-rel','locked bank new paired improvement','PASS','fixed_effects.csv','DEV original projection only',''],['B4-abs','fixed query long binding','FAIL','fixed.csv','earliest old query always wrong','']])
assert all(Path(v).exists() for r in rows[1:] for v in r[3].split(' | ') if v)
with open('TRACEABILITY.csv','w') as f:csv.writer(f).writerows(rows)
