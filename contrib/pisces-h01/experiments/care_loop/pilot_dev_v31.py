"""Reconstruction after executor loss. V3.1 canonical ID correction only."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import json,time,resource
from . import pilot_dev_v2 as v2, pilot_dev_v3 as v3

def canonical(public,proposal):
    if proposal is None: return None
    o,*rest=proposal
    if o.id.startswith("struct-"):
        ident="care-"+sha256(json.dumps([o.subject,o.scope,o.goal],ensure_ascii=False).encode()).hexdigest()[:32]
        return (replace(o,id=ident),*rest)
    return proposal

def ask(public,arm):
    return canonical(public,v3.propose_ask(public,arm))

def assess_case(public,hidden,arm):
    orig=(v2.propose_ask,v2.propose_help)
    try:
        v2.propose_ask=ask;v2.propose_help=v3.propose_help
        return v2.assess_case(public,hidden,arm)
    finally:v2.propose_ask,v2.propose_help=orig

def run(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    cpu=time.process_time();wall=time.monotonic()
    rows=[assess_case(p,h,a) for p,h in v3.instances(v3.FRESH) for a in v3.ARMS]
    prev=json.loads((Path(__file__).parent/'results/pilot_dev_v3/fresh/raw.json').read_text())
    orig=v2.ARMS
    try:
        v2.ARMS=v3.ARMS
        old,new=v2.totals(prev),v2.totals(rows)
    finally:v2.ARMS=orig
    raw=v2.enc(rows)+'\n';(out/'raw.json').write_text(raw)
    summary=dict(mode='RECONSTRUCTION_V31_SAME_DEV_REGRESSION_ONLY',old=old,new=new,rows=len(rows),cpu=time.process_time()-cpu,wall=time.monotonic()-wall,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,raw_sha256=sha256(raw.encode()).hexdigest(),api_calls=0,gpu=False,external_actions=0)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');return summary

if __name__=='__main__':print(json.dumps(run(Path(__file__).parent/'results/pilot_dev_v31_reconstructed'),indent=2))
