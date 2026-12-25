from pathlib import Path
import json
rows={}
for file in Path('.').glob('*.log'):
    for s in file.read_text().splitlines():
        if s.startswith('{"cpu":'):rows[file.stem]=json.loads(s)
total=sum(r['cpu'] for r in rows.values())
d=dict(measured=total,overhead_reserve=150,ceiling=900,accounted=total+150,prior_accounted=5242.607522086+1774.995274654,by_process=rows,USD=0,GPU=False,thread_per_worker=1,max_compute_workers=2,per_world_state_B=43424,per_query_state_copy_B=43424,reader_input_B=10384,slots_B=432,primal_B=(2596*109+18*32*2)*4,scope='CPU samples plus reserve for micro failure, startup, checks, scoring, packaging and unmetered tails. Counted before 02:11 UTC. Temporary activations not included in payload.')
print(total,total+150)
Path('LEDGER.json').write_text(json.dumps(d,indent=2))
assert total+150<=900
