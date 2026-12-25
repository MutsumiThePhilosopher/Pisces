import json,re,hashlib,ast
from pathlib import Path
from statistics import mean
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
r={}
for k in 'pre init wide delta gru lstm pool none'.split():
    a=[json.loads(p.read_text()) for p in sorted(Path('models').glob(k+'*.json'))]
    assert len(a)==3
    r[k]=dict(params=a[0]['params'],state_bytes=dict(pre=43424,init=43424,wide=43424,none=0).get(k,512),wall=sum(w['wall'] for w in a),cpu=sum(w['cpu'] for w in a),rssKiB=max(w['rss'] for w in a),distinct=[w['distinct'] for w in a],dev=[w['dev'] for w in a],first_grad=[w['dx'][0] if w['dx'] else None for w in a])
logs={}
for file in ['preflight','parity','dev','dev2','native','conflict','confirm','confirm2','position','match','block','scratch','stream','codec','paths','joint','validate']:
    vals=[float(x) for x in re.findall(r"""['"]cpu['"]: ([0-9.]+)""",Path(file+'.log').read_text())]
    logs[file]=sum(x for x,y in zip(vals,vals[1:]+[-1]) if x>y)
s=Path('sealed.log').read_text()
logs['sealed']=sum(map(float,re.findall(r'ru_(?:u|s)time=([0-9.]+)',s)))
ledger=dict(limits={'wall_s':2700,'cpu_s':4000,'rss_GiB':4,'new_disk_MiB':400,'threads_each':1,'processes':2},start_utc='2026-12-24 12:28',training=r,others_cpu=logs,subtotal_cpu=sum(w['cpu'] for w in r.values())+sum(logs.values()),overhead_reserve_cpu=400,usd=0,devices=['CPU'],notes='Per-process CPU samples; reserve covers startup, failed native shape probe, scoring, tests, administration and unmetered tails. Not billing data.')
Path('ledger.json').write_text(json.dumps(ledger,indent=2))
print(ledger['subtotal_cpu'],logs)
