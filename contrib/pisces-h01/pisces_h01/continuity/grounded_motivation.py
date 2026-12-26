"""Synthetic research only: narrow evidence provenance, not learned semantics."""
import json
from math import isfinite
from ..codec import key, hashed
from .journal import parents


TARGET_CHECK = "synthetic.h02-target-check"


def observation(j, ref, allowed, *, allow_edits=False):
    e=j.events.get(ref)
    if not e or e["kind"]!="inbox.ingested" or not set(e["domains"])<=set(allowed):
        return None
    detail=j.detail(ref)
    entries=[c for c in detail["changes"] if c["collection"]=="inbox"]
    if len(entries)!=1:
        return None
    entry=entries[0]
    o=entry["data"]["observation"]
    current=j.get("inbox",entry["id"])
    head=j.get("stream",key("segment",o["source"],o["segment"]))
    phases=("final","edited") if allow_edits else ("final",)
    if (not current or current.ref!=ref or not head or head.data["id"]!=entry["id"]
            or o["phase"] not in phases or o["coverage"]!="covered" or o["source"]=="paired.dm"):
        return None
    return o,set(parents(e,detail))


def _covered_pair(j,row,active,marker,service,check_refs,allowed,sources):
    """Existing signed service/observer proof shared by objective checks."""
    if not row or not isinstance(check_refs,(tuple,list)) or len(check_refs)!=2 or len(set(check_refs))!=2:
        return None
    a,b=check_refs
    ea,eb,end=(j.events.get(r,{}) for r in (a,b,service))
    activation=j.events.get(row.ref,{})
    if not (end.get("kind")=="focus.yielded" and set(end["domains"])<=set(allowed)
            and (end["epoch"],end["grant"])==(marker.get("epoch"),marker.get("grant"))
            and marker["through"]==activation.get("seq")
            and ea.get("seq",2**53)<=marker["through"]<eb.get("seq",0)<=end.get("seq",0)):
        return None
    payload=j.detail(service)
    rows=[c["data"] for c in payload["changes"] if c["collection"]=="service"]
    if (payload["facts"].get("thread")!=active["thread"] or payload["facts"].get("role")!="monolith"
            or len(rows)!=1 or rows[0].get("thread")!=active["thread"]
            or rows[0].get("role")!="monolith" or rows[0].get("state")!="closed"
            or rows[0].get("owner")!=marker.get("epoch") or rows[0].get("reason")!="local_final"
            or rows[0].get("code")!=0 or rows[0].get("errors")!=[]):
        return None
    links=parents(end,payload)
    acquired=[]
    for ref in links:
        e=j.events.get(ref,{})
        if (e.get("kind")=="focus.acquired" and (e.get("epoch"),e.get("grant"))==(end["epoch"],end["grant"])
                and marker["through"]<e.get("seq",0)<eb.get("seq",0) and set(e["domains"])<=set(allowed)):
            detail=j.detail(ref)
            if any(c["collection"]=="service" and c["data"].get("segment")==rows[0].get("segment")
                   and c["data"].get("thread")==active["thread"] and c["data"].get("state")=="active"
                   and c["data"].get("owner")==marker["epoch"] and c["data"].get("role")=="monolith"
                   for c in detail["changes"]):
                acquired.append(ref)
    if len(acquired)!=1:
        return None
    aa,bb=observation(j,a,allowed),observation(j,b,allowed)
    if not aa or not bb:
        return None
    oa,ra=aa
    ob,rb=bb
    if not (oa["source"]==ob["source"] and oa["source"] in sources and oa["segment"]!=ob["segment"]
            and oa["threads"]==ob["threads"]==[active["thread"]] and {row.ref,a,acquired[0]}<=rb):
        return None
    return oa,ob,(a,b)


def target_feedback(before, after):
    """Compare one typed objective fixed by the observer before the service."""
    common = {"target", "field", "version", "value"}
    if (type(before) is not dict or type(after) is not dict
            or set(before) != common | {"expected", "history"} or set(after) != common
            or any(type(before[k]) is not str or not before[k] or before[k] != after[k]
                   for k in ("target", "field"))
            or any(type(row["version"]) is not int or row["version"] < 0 for row in (before, after))
            or after["version"] < before["version"] or type(before["history"]) is not list):
        return "unknown"
    expected, old, new = before["expected"], before["value"], after["value"]
    values = [old, new, *before["history"]]
    if type(expected) in (str, bool):
        if any(type(value) is not type(expected) for value in values):
            return "unknown"
        advanced = old != expected and new == expected and expected not in before["history"]
    elif type(expected) in (int, float):
        try:
            if not all(type(value) in (int, float) and isfinite(value) for value in [expected, *values]):
                return "unknown"
            advanced = (min(old, expected) <= new <= max(old, expected)
                        and abs(new - expected) < min(abs(value - expected) for value in (old, *before["history"])))
        except OverflowError:
            return "unknown"
    else:
        return "unknown"
    if after["version"] == before["version"]:
        return "unchanged" if type(new) is type(old) and new == old else "unknown"
    return "useful" if advanced else "unchanged"


def covered_feedback(j,row,active,marker,service,check_refs,allowed):
    """Judge typed objective checks separately from a legacy observation digest."""
    pair=_covered_pair(j,row,active,marker,service,check_refs,allowed,("synthetic.h02-check",TARGET_CHECK))
    if not pair:return "unknown",()
    oa,ob,roots=pair
    try:
        x,y=json.loads(oa["content"]),json.loads(ob["content"])
    except (ValueError,TypeError):
        return "unknown",()
    if oa["source"] == TARGET_CHECK:
        # A current signed sample can still survive from a previous owner as
        # a stream head. A new service may only settle its own owner scope.
        owner = (j.boot, j.epoch, j.grant)
        if (j._domain != "synthetic" or oa["domain"] != "synthetic" or ob["domain"] != "synthetic"
                or any((e["boot"], e["epoch"], e["grant"]) != owner for e in map(j.events.__getitem__, roots))):
            return "unknown", ()
        if not all(type(sample) is dict and sample.get("target") == active["id"] for sample in (x, y)):
            return "unknown", ()
        result = target_feedback(x, y)
        return (result, roots) if result != "unknown" else ("unknown", ())
    if not all(type(z) is dict and set(z)=={"target","value_digest"} and z["target"]==active["id"]
               and type(z["value_digest"]) is str and len(z["value_digest"])==64
               and all(c in "0123456789abcdef" for c in z["value_digest"]) for z in (x,y)):
        return "unknown",()
    return ("unchanged" if x==y else "useful"),roots


def probe_identity(raw,hypotheses,work_refs):
    """Exact semantic/source fingerprint; unrelated deck updates do not reset novelty."""
    return key("h02-probe",raw["id"],hashed([raw,hypotheses,list(work_refs)]))

def covered_probe_feedback(j,row,active,marker,service,check_refs,allowed,deck):
    """Only explicit synthetic observer binary evidence can resolve a probe.
    Hash changes are irrelevant; no model self-assessment becomes a reward.
    """
    from math import log2
    if not deck or deck.ref not in active["refs"] or not set(deck.domains)<=set(allowed):
        return "unknown",()
    w=j.get("workset",active["thread"])
    if not w:return "unknown",()
    im=w.data["material"].get("impression",{})
    work_refs=tuple(dict.fromkeys((w.ref,*im.get("supports",()),*im.get("challenges",()))))
    planned=next((p for p in deck.data["probes"] if p["thread"]==active["thread"] and
                  probe_identity(p,deck.data["hypotheses"],work_refs)==active["id"]),None)
    if not planned:return "unknown",()
    pair=_covered_pair(j,row,active,marker,service,check_refs,allowed,("synthetic.h02-probe",))
    if not pair:return "unknown",()
    oa,ob,roots=pair
    try:
        x,y=json.loads(oa["content"]),json.loads(ob["content"])
        if (set(x)!={"target","unknown","value_digest"} or set(y)!={"target","positive","value_digest"}
                or x["target"]!=active["id"] or y["target"]!=active["id"]
                or x["unknown"] is not True or type(y["positive"]) is not bool):
            return "unknown",()
        if not all(isinstance(z["value_digest"],str) and len(z["value_digest"])==64 and
                   all(c in "0123456789abcdef" for c in z["value_digest"]) for z in (x,y)):
            return "unknown",()
        weights={h["id"]:h["weight"] for h in deck.data["hypotheses"]}
        likelihoods=dict(planned["likelihoods"])
        if set(weights)!=set(likelihoods) or any(v<=0 for v in weights.values()):return "unknown",()
        mass=sum(weights.values())
        prior=[weights[k]/mass for k in weights]
        post=[p*(likelihoods[k] if y["positive"] else 1-likelihoods[k]) for p,k in zip(prior,weights)]
        norm=sum(post)
        if not norm:return "unknown",()
        entropy=lambda ps:-sum(p*log2(p) for p in ps if p>0)
        delta=entropy(prior)-entropy([p/norm for p in post])
        if delta>1e-9:return "useful",roots
        if abs(delta)<=1e-9:return "unchanged",roots
        return "unknown",()
    except (KeyError,TypeError,ValueError,ZeroDivisionError,OverflowError):
        return "unknown",()


def feedback_ref_current(j,ref,allowed):
    if j.events.get(ref,{}).get("kind")=="focus.yielded":
        from .native_reading import current
        return current(j,ref,allowed)
    if observation(j,ref,allowed):return True
    deck=j.get("cursor",key("image-probe-deck",j.control.root))
    return bool(deck and deck.ref==ref and set(deck.domains)<=set(allowed))


def probe_feedback_deck(j,ref,allowed):
    """Recover the exact signed activation-to-current-deck proof."""
    x=observation(j,ref,allowed)
    if not x or x[0]["source"]!="synthetic.h02-probe":return None
    try:target=json.loads(x[0]["content"])["target"]
    except (ValueError,KeyError,TypeError):return None
    deck=j.get("cursor",key("image-probe-deck",j.control.root))
    if not deck or not set(deck.domains)<=set(allowed):return None
    for parent in x[1]:
        event=j.events.get(parent)
        if not event or not set(event["domains"])<=set(allowed):continue
        for c in j.detail(parent)["changes"]:
            if c["collection"]=="cursor" and c["id"]==key("image-dmn",j.control.root):
                act=c["data"].get("active") or {}
                if act.get("kind")=="probe" and act.get("id")==target and deck.ref in act.get("refs",()):
                    return deck.ref
    return None


def relation(j,t,w,allowed):
    """One exact signed unresolved cue with independently observed direct roots."""
    material=w.data["material"]
    claim=material.get("impression")
    if not claim or not claim["cue"].strip():
        return None
    norm=lambda s:" ".join(s.casefold().split())
    q=next((q for q in material.get("questions",[]) if norm(q)==norm(claim["cue"])),None)
    if not q:
        return None
    sources=[]
    for ref in sorted(set(claim["supports"]+claim["challenges"])):
        e=j.events.get(ref)
        if not e or e["kind"] not in ("workset.committed","thread.created") or not set(e["domains"])<=set(allowed):
            continue
        detail=j.detail(ref)
        tid=detail["facts"]["thread"]
        current=j.get("workset",tid)
        if tid==t.data["id"] or not current or current.ref!=ref or j.get("followup",tid):
            continue
        for root in parents(e,detail)[:16]:
            valid=observation(j,root,allowed)
            if valid:
                o,ancestry=valid
                sources.append((tid,ref,root,o,ancestry))
                break
    for i,a in enumerate(sources):
        for b in sources[i+1:]:
            if (a[0]!=b[0] and a[2]!=b[2] and a[3]["source"]!=b[3]["source"]
                    and not ((a[4]&b[4])-{j.control.root}) and a[2] not in b[4] and b[2] not in a[4]):
                ident=key("image-grounded-pair",j._domain,t.data["id"],hashed(norm(q)),*sorted((a[2],b[2])))
                return ident,(w.ref,a[1],b[1],a[2],b[2])
    return None
