from pathlib import Path
import re,json
entries={}
for f in ['micro','baseline','left','right','repair','more','retest','probe_first','probe','eval','fixed1','fixed2','fixed_eval','fork','span','native','pad','density']:
    p=Path(f+'.log')
    if not p.exists():continue
    s=p.read_text()
    a=re.findall(r"'cpu': ([\d.]+), 'rss': (\d+)",s)
    if a:entries[f]=dict(cpu_s=float(a[-1][0]),maxrss_kib=int(a[-1][1]))
a=re.findall(r'\(([\d.]+), (\d+)\)',Path('oss.log').read_text())
entries['oss']=dict(cpu_s=float(a[-1][0]),maxrss_kib=int(a[-1][1]))
for f in ['sealed','fixed_seal']:
    p=Path(f+'.log')
    if not p.exists():continue
    s=p.read_text()
    vals=re.findall(r'ru_maxrss=(\d+)',s)
    if not vals:continue
    entries[f]=dict(cpu_s=sum(map(float,re.findall(r'ru_(?:u|s)time=([\d.]+)',s))),maxrss_kib=max(map(int,vals)))
total=sum(v['cpu_s'] for v in entries.values())
result=dict(per_process=entries,subtotal=total,reserve_s=300,cpu_ceiling=1800,prior_local_incl_reserves_s=json.loads(Path('../next/LEDGER.json').read_text())['total_local_including_earlier_s'],currency_USD=0,devices='CPU-only',measurement='CPU process samples, each sealed parent plus child rusage. Reserve covers process startup and tails, failed imports, score-only computations, inspections and packaging. Max 2 processes, 1 numerical thread per process. Wall ceiling 2700s from 01:16 UTC 2026-12-25. Storage ceiling 700MiB.',state_bytes=1024,query_h_bytes=192)
Path('LEDGER.json').write_text(json.dumps(result,indent=2))
print(total,300+total,max(v['maxrss_kib'] for v in entries.values()))
assert 300+total<=1800
