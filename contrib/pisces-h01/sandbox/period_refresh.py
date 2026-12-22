"""A reviewed tool interruption may be followed by one explicitly funded study refresh.

No model, Slack or startup capability here. The operator must supply the entire
new boundary. Both failed and successful paid exercises consume the old funds.
"""
from dataclasses import replace

from pisces_h01.codec import fields,hashed,require,uid,unique_ids
from pisces_h01.config import private
from pisces_h01.continuity.journal import digest,integer
from pisces_h01.continuity.policy import OWL,PAIRED_OUTPUT
from pisces_h01.continuity import restart_review
from pisces_h01.continuity.providers.tariff import estimates

SCHEMA="pisces.paired.until/11"
ALLOW="one-checked-study-after-feedback-same-funds"


def required(obj):
    # A same-window notes handoff carries the already charged study.
    return obj["schema"] == SCHEMA or (
        obj.get("allow") == restart_review.ALLOW and restart_review.for_terms(obj) is not None)


def fee(obj):
    require(("refresh" in obj)==required(obj),"study_scope")
    if not required(obj):
        return 0
    x=fields(obj["refresh"],("boundary","trials","receipts","peak_micro"))
    digest(x["boundary"])
    digest(x["receipts"])
    trials=unique_ids(x["trials"],minimum=1)
    expected=ALLOW if obj["schema"]==SCHEMA else restart_review.ALLOW
    require(trials[-1]==obj["study"] and obj["allow"]==expected,"study_scope")
    return integer(x["peak_micro"],1,len(trials)*2_000_000)


def charged(meter,obj):
    amount=fee(obj)
    return replace(meter,flash=meter.flash+amount) if amount else meter


def inherited(obj,parent,started):
    """One handoff after the existing 50k approval, before its original deadline."""
    from . import period_epoch as epoch,period_span as span
    fee(obj)
    policy=epoch.clock_policy(obj)
    if policy:
        return policy.inherited(obj,parent,started)
    if obj["schema"]!=SCHEMA:
        return all(obj[k]==parent[k] for k in ("funding","until","context","study","pair"))
    return (parent["schema"]==epoch.RESIZE and obj["allow"]==ALLOW
            and obj.get("owl")==parent.get("owl")==OWL
            and obj.get("reading")==parent.get("reading")
            and "agency" not in obj and "agency" not in parent
            and all(obj[k]==parent[k] for k in (*epoch.FIXED,"funding","context","pair"))
            and parent["max_output"]==parent["flash_output"]==PAIRED_OUTPUT
            and parent["study"] not in obj["refresh"]["trials"]
            and started<parent["until"]<=obj["until"]<=parent["funding"]["issued"]+span.MAXIMUM
            and obj["until"]-parent["until"]<=8*3600)


def audit(path,report):
    """Recompute the peak debit from the original, terminal per-dispatch receipts."""
    from . import deep_trial as trial,managed_period as owner
    ident=uid(path.name)
    record=owner.read(path/"trial")
    require(record["trial"]==report["trial"]==ident and record["live"] is True
            and report["external"] is True and report["synthetic"] is True
            and report["schema"]=="pisces.synthetic.deepseek/1"
            and hashed(record["seed"])==report["seed_hash"]
            and record["until_ms"]==report["start"]+trial.STUDY*1000
            and record["calls"]==report["max_calls"]==2*trial.COUNT
            and record["cap"]==report["price_cap_micro_cny"]==2*trial.CAP
            and report["start"]<=report["end"]<=record["until_ms"]
            and [x["mode"] for x in report["results"]]==list(trial.CASES),"study_history")
    total=0
    for result in report["results"]:
        mode=result["mode"]
        folder=private(path/mode,True)
        b=trial.config(mode,False)
        rows=result["wire"]
        require(owner.read(folder/"result")==result and result["simulated"] is False
                and result["model"]==trial.MODEL and result["currency"]=="CNY"
                and 1<=len(rows)<=trial.COUNT and result["result"]["stopped"]
                and not result["result"]["unknown"]
                and all(len(list(folder.glob(kind+"-*")))==len(rows)
                        for kind in ("reserve","dispatch","outcome")),"study_incomplete")
        hold=0
        for i,w in enumerate(rows,1):
            reserved=owner.read(folder/f"reserve-{i:02}")
            dispatch=owner.read(folder/f"dispatch-{i:02}")
            require(w==owner.read(folder/f"outcome-{i:02}") and w["number"]==i
                    and w["status"]=="terminal" and w["http"]==200 and w["usage"]
                    and w["unit"]==dispatch["unit"]==reserved["unit"]
                    and w["sent_at"]==dispatch["at"] and report["start"]<=w["at"]<=w["sent_at"]
                    <=w["ended_at"]<=report["end"] and all(w[k]==v for k,v in reserved.items())
                    and w["hold"]==b.price(b.max_input,b.max_output),"study_terminal")
            use=w["usage"]
            n=integer(use["in_tok"],1,b.max_input)
            cached=integer(use["cached"],0,n)
            cost=b.price(n,integer(use["out_tok"],1,b.max_output),cached)
            require(use["uncached"]==n-cached and w["quoted"]==estimates(b.model,use)
                    and cost==max(w["quoted"])<=w["hold"],"study_charge")
            hold+=w["hold"]
            total+=cost
        require(hold==result["reserve_micro"]<=trial.CAP,"study_reserve")
    return total


def evidence(trials,issued,started,boundary):
    """No selection of a passing subset. Count every study in this funding window."""
    from . import deep_trial as trial,managed_period as owner,period_pair
    root=private(trial.ROOT,True)
    ids=unique_ids(trials,minimum=1)
    allowed=set(ids)
    for path in root.iterdir():
        if path.name not in allowed and (path/"trial").exists():
            origin=owner.read(private(path,True)/"trial")["until_ms"]-trial.STUDY*1000
            require(not issued*1000<=origin<=started*1000,"study_omitted")
    cost=0
    prev=issued*1000
    receipts=[]
    for ident in ids:
        path=private(root/ident,True)
        report=owner.read(path/"report")
        require(prev<=report["start"]<=report["end"]<=started*1000,"study_clock")
        cost+=audit(path,report)
        prev=report["end"]
        receipts.append(hashed(report))
    period_pair.passed(report,ids[-1],started*1000)
    return dict(boundary=digest(boundary),trials=ids,receipts=hashed(receipts),peak_micro=cost)


def verify(obj,started,boundary):
    fee(obj)
    approval=restart_review.for_terms(obj)
    # Earlier studies are already charged in the verified parent ledger.
    since=approval.closed if approval else obj["funding"]["issued"]
    require(obj["refresh"]==evidence(obj["refresh"]["trials"],since,
                                    started,boundary),"study_evidence")
