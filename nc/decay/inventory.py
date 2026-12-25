import csv,json,hashlib,os,sys,platform,ast
from pathlib import Path
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
prev=Path('../cycle')
with open(prev/'TRACEABILITY.csv') as f:r=list(csv.reader(f))
for row in r[1:]:
    if row[3]:row[3]=' | '.join('../cycle/'+k for k in row[3].split(' | '))
for name,test,status,src,note in [
('D1','long retention','FAIL','position.csv','16 DEV pairs, frozen CMM'),
('D1-R','native batched logits','FAIL','sealed.log','2/8 absolute tolerance, 8/8 same bits'),
('D2','prefix interference','PARTIAL','factor.csv','initial-state intervention'),
('D3','position probe','PASS','probe.csv','only positional information at one additional write'),
('D4','safe prefix reset','FAIL','confirm.csv','old content lost'),
('D5','read three distinct bindings','PASS','bind.csv','fixed 27 rows, supervised structured encoding'),
('D5-long','one extra write','FAIL','bind.csv','both insertion directions'),
('D6','pretraining attribution','FAIL','match_gain.csv','no 5pp gain vs step0 or locked B'),
('D7','conflicts','FAIL','revision.csv','no absent channel'),
('D8','learned offset relative contrast','PASS','update_stats.log','relative only'),
('D8-absolute','near missing','FAIL','update.csv','not RESET'),
('D9','shared threshold sufficient','FAIL','margin.csv','exposed regression'),
('D10','aligned classifier contrast','PASS','support_stats.log','relative only'),
('D10-absolute','per-layout gates','FAIL','support.csv','first bystander and low recall'),
('D11','length transfer','FAIL','shift.csv','exposed subset'),
('D-R','single closed parity','PASS','verify.log','22 samples in total')]:
    r.append([name,test,status,src,note,''])
assert all(Path(p).exists() for row in r[1:] for p in row[3].split(' | ') if p)
with open('TRACEABILITY.csv','w') as f:csv.writer(f).writerows(r)
files=[prev/'SHA256SUMS',Path('../ENV.lock'),Path('../deps.json'),Path('../frozen/core.py'),Path('../frozen/common.py'),Path('../frozen/BASELINE_MANIFEST.json')]
files+=list(Path('../../contrib/pisces-h01/experiments/h05/harness').glob('*.py'))
root=Path(os.environ['REC'])/'files/pisces-h05-p1g/r1221a'
raw={k:sha(root/k) for k in ('memory-0.pt','memory-200000.pt','train.py','probe.py')}
Path('BASELINE_MANIFEST.json').write_text(json.dumps(dict(base='ce9181b9986e71025b684c634d82d4b5bed0c4d7',branch='research/h05-nc',upstream={str(p):sha(p) for p in files},private_r1221a=raw,python=sys.version,platform=platform.platform(),license='Local private research only, no redistribution of recovery files'),indent=2))
paths=[Path(x) for x in ['../frozen/core.py','head.py','adapter.py','head_adapter.py','support_adapter.py','support.py','update.py']]
Path('calls.json').write_text(json.dumps({str(p):{str(n.lineno)+' '+n.name:sorted({ast.unparse(k.func) for k in ast.walk(n) if isinstance(k,ast.Call)}) for n in ast.walk(ast.parse(p.read_text())) if isinstance(n,ast.FunctionDef)} for p in paths},indent=2))
