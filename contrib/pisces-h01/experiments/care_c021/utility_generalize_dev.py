"""Extended deterministic C02.5 DEV, typed verified benefit outcomes only."""
from pathlib import Path
from itertools import product
import random,json,resource,time
from .contracts import Case,Finding
from .utility import Feedback,train_feedback,assess
from .utility_generalize import assess_generalized

def run(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[];start=time.process_time()
    for seed in range(7511,7516):
        r=random.Random(seed); keys=sorted(str(r.getrandbits(36)) for _ in range(4))
        values=[str(r.getrandbits(36)) for _ in range(5)]
        scope="s"+str(seed);goal="g"+str(seed);polarity=bool(r.randrange(2))
        law=lambda v: ((v[0]==v[1])!=(v[2]==v[3]))==polarity
        full=list(product(values[:3],repeat=4));r.shuffle(full)
        train=full[:60];held=full[60:]
        prior=tuple(Feedback(f"p-{i}",scope,goal,tuple(zip(keys,v)),law(v)) for i,v in enumerate(train))
        model=train_feedback(prior);allowed={"current",*(p.ref for p in prior)}
        novel=list(product(values[3:],repeat=4))
        cases=[("old_new_tuple",v,law(v)) for v in held]+[("novel",v,law(v)) for v in novel]+[("hidden_drift",v,not law(v)) for v in novel]
        for group,v,target in cases:
            c=Case(scope,tuple(zip(keys,v)),goal,("current",))
            f=Finding("obstacle",.9,("current",),"synthetic actual obstacle")
            for name,fun in (("exact",assess),("generalized",assess_generalized)):
                d=fun(c,f,model,allowed_refs=allowed)
                rows.append(dict(seed=seed,group=group,arm=name,target=target,decision=d.action,reason=d.reason,
                                 refs=d.refs,correct=(d.action=="ask_candidate" if target else d.action=="wait")))
    summary={}
    for group in sorted({r["group"] for r in rows}):
        summary[group]={}
        for arm in ("exact","generalized"):
            rs=[r for r in rows if r["group"]==group and r["arm"]==arm]
            summary[group][arm]=dict(n=len(rs),correct=sum(r["correct"] for r in rs),
                  ask=sum(r["decision"]=="ask_candidate" for r in rs),wait=sum(r["decision"]=="wait" for r in rs),
                  unknown=sum(r["decision"]=="observe" for r in rs),
                  false_ask=sum(not r["target"] and r["decision"]=="ask_candidate" for r in rs))
    report=dict(summary=summary,cpu_seconds=time.process_time()-start,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                model_calls=0,api_cost_usd=0,mode="DEV_TYPED")
    (out/"utility_generalize_raw.jsonl").write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in rows))
    (out/"utility_generalize_summary.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")
    return report

if __name__=="__main__":
    print(json.dumps(run(Path(__file__).parent/"results"/"utility_generalize"),indent=2))
