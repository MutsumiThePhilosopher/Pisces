"""Reconstructed paired compact-proof pilot. Prior raw is not recovered."""
from pathlib import Path
from hashlib import sha256
from dataclasses import asdict
import json,resource,time
from . import pilot_dev_v2 as v2,pilot_dev_v3 as v3,pilot_dev_v31 as v31
from .compact_pilot import compact_pulse
from .pilot import pulse as full_pulse
from .compact_proof import charge

REPRO=tuple(range(103501,103506))
FRESH=tuple(range(113501,113506))
OLD=v3.FRESH
ARMS=('B2m','B2m_compact','B7','B7_compact','B7m','B7m_compact')

def cases(seeds):
    orig=v2.SEEDS
    try:
        v2.SEEDS=seeds;return list(v2.instances())
    finally:v2.SEEDS=orig

def assess_case(p,h,arm):
    base=arm.removesuffix('_compact')
    compact=arm.endswith('_compact')
    diagnostics=[]
    def pulse(o,offers,ce,ae,auth,fixture,**kwargs):
        before=len(ae)
        board,result=(compact_pulse if compact else full_pulse)(o,offers,ce,ae,auth,fixture,**kwargs)
        accepted=[e for e in ae[before:] if e.kind=='accepted']
        cards=[c for group in board.get('broadcasts',()) for c in group.get('cards',())]
        diagnostics.append(dict(decisions=board.get('decisions'),charge=charge(cards),accepted=[asdict(e) for e in accepted],expected_refs=list(o.refs),authority_count=len(auth.refs),admitted=all(set(e.refs)<=auth.refs for e in accepted),exact_proof=all(set(e.refs)==set(o.refs) for e in accepted)))
        return board,result
    saved=v2.propose_ask,v2.propose_help,v2.pulse
    try:
        v2.propose_ask=v31.ask;v2.propose_help=v3.propose_help;v2.pulse=pulse
        row=v2.assess_case(p,h,base)
    finally:v2.propose_ask,v2.propose_help,v2.pulse=saved
    row.update(arm=arm,diagnostics=diagnostics)
    return row

def run(out,seeds):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    start=time.process_time();wall=time.monotonic()
    cs=cases(seeds);rows=[];public=[];hidden=[];histories={}
    for p,h in cs:
        v=v2.public_dict(p);past=v.pop('past');ph=v2.hashstr(past);histories[ph]=past;v['past_ref']=ph
        ident=v2.hashstr((h.seed,h.world,h.novelty,h.scenario))
        public.append(dict(id=ident,public=v));hidden.append(dict(id=ident,**asdict(h)))
        for a in ARMS:rows.append(assess_case(p,h,a))
    pairs=[(p1,p2)for (p1,h1),(p2,h2)in zip(cs,cs[1:]) if h1.scenario=='ask_obstacle' and h2.scenario=='ask_clear']
    orig=v2.ARMS
    try:v2.ARMS=ARMS;metrics=v2.totals(rows)
    finally:v2.ARMS=orig
    hashes={}
    for name,data in [('raw',rows),('public',public),('past',histories),('evaluator',hidden)]:
        raw=v2.enc(data)+'\n';(out/(name+'.json')).write_text(raw);hashes[name]=sha256(raw.encode()).hexdigest()
    summary=dict(mode='RECONSTRUCTED_DEV_NOT_CONFIRMATION',seeds=seeds,n=len(cs),rows=len(rows),public_pairs=len(pairs),leaks=sum(v2.public_dict(a)!=v2.public_dict(b)for a,b in pairs),metrics=metrics,exact_full_overlap=sum(any(f.context==h.complete_facts for f in p.past.help_feedback) for p,h in cs if h.scenario in ('ask_obstacle','ask_clear','known_obstacle','known_clear')),hashes=hashes,cpu=time.process_time()-start,wall=time.monotonic()-wall,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,api_calls=0,gpu=False,external_actions=0)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');return summary

if __name__=='__main__':
    import sys
    key=sys.argv[1] if len(sys.argv)>1 else 'fresh'
    seeds={'old':OLD,'repro':REPRO,'fresh':FRESH}[key]
    print(json.dumps(run(Path(__file__).parent/('results/pilot_dev_v4_reconstructed_'+key),seeds),indent=2))
