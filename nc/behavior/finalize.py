import ast,hashlib,csv,json
from pathlib import Path
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,x):Path(name+'.json').write_text(json.dumps(x,indent=2)+'\n')
up=Path('../next')
paths=[up/p for p in ['sources.json','sources.py','eval_oss.py','engine.py','fit.py','bridge.py','sympy.npz','SHA256SUMS']]+list((up/'weights').glob('*.npz'))+list((up/'out').glob('*.npz'))+[Path(p) for p in ['../ENV.lock','../deps.json','../revoke/SHA256SUMS','../revoke/BASELINE_MANIFEST.json']]
write('BASELINE_MANIFEST',dict(base='a44f121f88e58fa40970729dfb0e5f3292165dde',frozen={str(p):sha(p) for p in sorted(paths)},sources='numpy.json',data=['prose','call','both','removed','cross'],licenses='NumPy and SymPy installed distribution licenses. Local research. Only hashes and derived features.',seeds=[11,23,47],groups=70164,questions=84365,bootstrap=710))
def last(name):return Path(name+'.log').read_text().splitlines()[-1]
def pair(name):return tuple(map(float,last(name).split()))
runs={k:pair(k) for k in ['preflight','extract','sealed','cal']}
for k in ['eval','micro','cross']:runs[k]=ast.literal_eval(last(k)[last(k).index('('):])
total=sum(t for t,r in runs.values())
assert total+65<=240
write('LEDGER',dict(samples=runs,unit=['process CPU seconds','peak RSS KiB'],metered_s=total,reserve_s=65,charged_s=total+65,local_including_reserves_s=total+65+json.load(open('../revoke/LEDGER.json'))['local_including_reserves_s'],cap_s=240,disk_cap_MiB=115,worker_threads=1,GPU=False,USD=0,state_B=2048,scope='Reserve includes initial missing Path failure, scoring, environment checks, startup, verification and packaging. Sealed sums parent and child CPU, RSS max per process.'))
rows=list(csv.reader(open('../revoke/TRACEABILITY.csv')))
for row in rows[1:]:
    if row[3]:row[3]='../revoke/'+row[3]
with open('TRACEABILITY.csv','w') as f:
    w=csv.writer(f);w.writerows(rows)
    for k,target,status,path,scope in [
        ('X1','NumPy localization','PARTIAL','summary.csv','DEV only, no execution'),
        ('X1-bridge','joint prompt improvement','FAIL','effects.csv','worst seed below 5pp'),
        ('X1-rec','query advantage','FAIL','effects.csv','zero higher'),
        ('X1-idle','idle advantage','FAIL','effects.csv','zero higher'),
        ('X1-sealed','worker parity','PASS','reads/','one example per seed phase'),
        ('X2','abstention calibration','FAIL','calibration.csv','accuracy vs rejection'),
        ('X3','question crossing','FAIL','cross_effects.csv','donor below gate')]:
        w.writerow([k,target,status,path,scope,''])
