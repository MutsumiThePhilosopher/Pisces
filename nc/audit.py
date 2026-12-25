import gzip,json,re,collections,hashlib
from pathlib import Path
import numpy as np
traces={}
for f in sorted(Path('.').glob('native*.log.gz')):
    procs={}
    for l in gzip.open(f,'rt',errors='replace'):
        p=l.split()[0]
        if 'execve(' in l and 'closed_worker.py' in l:
            procs[p]=dict(filters=0,opens=0,blocked=0,unexpected=[],network=[])
        if p not in procs:continue
        r=procs[p]
        if 'seccomp(SECCOMP_SET_MODE_FILTER' in l and 'TSYNC' in l and '= 0' in l:r['filters']+=1
        if 'openat(' in l or ' open(' in l:
            r['opens']+=1
            if r['filters']>=2:
                if 'EPERM' in l:r['blocked']+=1
                else:r['unexpected'].append(l)
            if re.search(r'/(out|weights|replica|long|\.codex-attachments)/|/(paired|score|train)\.py',l):r['unexpected'].append(l)
        if 'socket(' in l or 'connect(' in l:
            r['network'].append(l.strip())
    traces[f.name]=procs
Path('syscalls.json').write_text(json.dumps(traces,indent=2))
print('native',[(k,len(t),sum(r['filters']==2 and r['blocked']==2 for r in t.values()),sum(len(r['unexpected']) for r in t.values())) for k,t in traces.items()])
counts=collections.Counter()
for p in sorted(Path('reads').glob('*.gz')):
    j=json.load(gzip.open(p))
    t=j['trace']
    name,z,side=p.name.split('.')[:3]
    label=['missing','reset'][int(z)]
    o=np.load('out/'+label+'.npz')
    ix=int(side),o['h'][0,0]
    prob=np.load('out/'+label+name+'.npz')['full'][ix]
    assert j['gold']==o['oracle'][ix]
    assert np.argmax(prob)==np.argmax(j['ref'])
    assert t['query_after_seal'] and t['sealed']['policy']['fds']==[0,1,2]
    assert not [a for a in t['result']['reads'] if a['phase'] in ('sealed_restore','sealed_query')]
    assert not [a for a in t['result']['network_events'] if a['phase']!='sealed_probe']
    counts[name[:-3]]+=int(prob.argmax()==j['gold'])
print('sealed',len(list(Path('reads').glob('*.gz'))),counts)
assert all(np.argmax(j['counts'])==4 for j in map(json.loads,open('curves.jsonl')) if j['step']==2000)
