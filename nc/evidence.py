from pathlib import Path as P
import json,hashlib,csv,ast,subprocess,sys,platform,importlib.metadata as meta
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(f,d):P(f).write_text(json.dumps(d,indent=2,ensure_ascii=False))
root=P('../../CMM')
files=subprocess.check_output(['git','-C',str(root),'ls-files']).decode().splitlines()
cmm={p:sha(root/p) for p in files}
assert cmm['uv.lock']=='a295be55839711c8222671afa33863abae03e8e1828a88190a89bb40c662c0fb'
lock=json.loads(P('UPSTREAM_LOCK.json').read_text())
lock['CMM_read_only']=dict(repo='SakanaAI/continuous-memory-machines',head=subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD']).decode().strip(),files=cmm,license='No root LICENSE or pyproject license found. Read-only inspection, no bundling.',weights='absent',task='AssociativeRecall 2..6 items x 3 vectors x 6 bits, padded 26 steps, final 3 BCE; 6400 / 32 x 1000 = 200000',requires='Python>=3.13 torch>=2.6,<2.7; NOT_RUN')
lock['unverified'].pop('CMM',None)
lock['unverified']['Plastic']='bbd20a0cefab40398e27b8118ecd2ed92d5729c0'
lock['ctm_drive']={'folder':'1vSg8T7FqP-guMDk1LU7_jZaQtXFP9sZg','parity.zip':18269943915,'downloaded':False}
dump('UPSTREAM_LOCK.json',lock)
calls={}
for p in [root/k for k in files if k.endswith('.py')]+list(P('.').glob('*.py'))+list(P('replica').glob('*.py')):
    try:t=ast.parse(p.read_bytes())
    except SyntaxError as e:
        calls[str(p)]=str(e);continue
    calls[str(p)]=[[n.name,n.lineno,sorted({ast.unparse(x.func)[:90] for x in ast.walk(n) if isinstance(x,ast.Call)})] for n in ast.walk(t) if isinstance(n,ast.FunctionDef)]
dump('candidate.ast.json',calls)
rows=[json.loads(l) for l in open('curves.jsonl') if json.loads(l)['step']==2000]
dump('DATA_MANIFEST.json',dict(assets='synthetic, no private production inputs',train='train.py, data.py; seeds 50101/50203/50307; 128000 histories per model; monitor 88888',paired='93001/93002; 512 world pairs shared; 16 ordered q per side; adjacent rows paired. out/{split}.npz i=4*a+b, v=op, h=corners, pos=positions, oracle=gold; model npz [1024,16,5] probabilities',replica=json.load(open('replica/reveal.json')),length='length.py 98412+n [+100*length when long]; long/n_l.npz i,v,keys,rev,y; per-model p. long first two delayed after prefix revisions.',oss='packaging 26.3 Apache-2.0 OR BSD-2-Clause, files in oss.json; 231 visible examples, regression only',idle='P0 test generator 7140000+i/8150000+i, world rows idle.npz',other='PREREG/; see SHA256SUMS for all datasets, predictions and weights',hashes={str(f):sha(f) for f in P('.').rglob('*.npz')},public_score_sources={'LoCoMo':'snap-research/LoCoMo old 505 regression only','LongMemEval':'xiaowu0162/LongMemEval unavailable','itsdangerous':'672971d66a2ef9f85151e53283113f33d642dabd regression only'}))
ledger=[('preflight',3.56,361872,'bench.jsonl'),('fit',sum(d['cpu'] for d in rows),max(d['rssKiB'] for d in rows),'curves.jsonl'),('pairs',7.075,405540,'score.log'),('replica',7.476,466752,'replica/ledger.json'),('length',63.398,488600,'length.log'),('P0 fit',35.496,None,'p0.log'),('P0 diagnostic',30.23,None,'diagnostic.log'),('P0 sealed',20.473,None,'p0closed.log'),('NC sealed',75.789,537032,'closed.log (conservative sum of peaks, excludes strace)'),('idle',1.592,354116,'idle.log'),('oss',json.load(open('oss.json'))['cpu'],json.load(open('oss.json'))['rss'],'oss.json'),('sketch',2.024,73000,'lexical.log'),('residue',2.177,268528,'residue.log'),('gate',4.527,286096,'gate.log'),('unit',13.162,385076,'unit.log'),('unit sealed',11.0,520480,'unit_closed.log')]
with open('RESOURCE_LEDGER.jsonl','w') as f:
 for k,c,r,p in ledger:print(json.dumps(dict(stage=k,cpu_s=c,rss_KiB=r,evidence=p)),file=f)
 print(json.dumps(dict(stage='bounds',cpu_measured_subtotal=sum(l[1] for l in ledger),reserve_s=1800,reason='setup, tests, retries, inspection, tracing, uninstrumented intervals; not a meter',wall_limit_s=3600,cpu_limit_s=5400,disk_limit_GiB=2,rss_limit_GiB=4,disk_before_bundle_MiB_approx=1020,threads=1,processes_max=2,production=False)),file=f)
 print(json.dumps(dict(stage='separately user-requested CTM storage check',seconds=10.72,usd_estimate=.00176,billed=None,final='EXITED',training=False)),file=f)
print('cpu',sum(l[1] for l in ledger))
h=P('../contrib/pisces-h01/experiments/h05')
evidence={'N01':'lexical.py','N02':'ABLATIONS.csv','N04':'idle.log','N05':'length.csv','N08':'ABLATIONS.csv','N09':'syscalls.json','PS-01':'reads/','PS-03':'idle.log','PS-04':'replica/results.json','PS-06':'idle.log','PS-07':'unit.log','PS-08':'lexical.log','PS-09':'curves.jsonl','PS-19':'bench.jsonl','PS-20':'SHA256SUMS'}
with open('TRACEABILITY.csv','w') as f:
 w=csv.writer(f);w.writerow(['id','requirement','NC_status','evidence','scope_or_gap','original_P0_status'])
 for a in list(csv.reader((h/'spec/traceability.csv').open()))[1:]:
    k=a[0]
    if '/' in k:continue
    w.writerow([k,a[1],'FAIL' if k=='N04' else 'PARTIAL' if k in evidence else 'NOT_RUN',evidence.get(k,''),a[3],a[4]])
 for r in [('NC0','P0 regression','PARTIAL','compare.py','720/720; two entity 54.82% drift'),('NC1-local','paired direct values','PASS','score.py','both 100%, synthetic only'),('NC1-erasure','old label probe','FAIL','residue.log','97.46-100% recoverable'),('NC1-unit','fixed unit gate','PARTIAL','unit.log','25.39%, no erasure proof'),('NC1-unit-parity','1e-5 batch parity','FAIL','unit_closed.log','5/6; single 6/6'),('NC1-original','P0.22 composition','NOT_RUN','','private missing'),('NC2','code lexical','PARTIAL','lexical.log','exposed single repo'),('NC3-query','query recurrence','NOT_RUN','','P0.1 historical FAIL'),('NC3-idle','4 vs 0 and FF','FAIL','idle.py','+1.63pp vs 0'),('NC4','world model','NOT_RUN','','gated'),('NC5','integration','NOT_RUN','','gated')]:w.writerow([*r,''])
