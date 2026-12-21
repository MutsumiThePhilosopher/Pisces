"""Conservative signed source proof for an explicit dormant continuation.

A successful work commit is a provenance pair, not independent evidence. This
module only validates a nomination for the existing motivation and Workspace.
"""
from ..codec import key
from .journal import parents


def _changes(payload, tid):
    return {c["collection"]:c["data"] for c in payload["changes"] if c["id"]==tid}


def _detail(j,ref,allowed,kinds):
    event=j.events.get(ref)
    if not event or event["kind"] not in kinds or not set(event["domains"])<=set(allowed):
        return None
    return j.detail(ref)


def possible(j,row,state,t,w):
    """Cheap metadata filter before any historical attachment inspection."""
    if (not t or not w or t.data.get("eligible_at") or not w.data["artifacts"]
            or not w.data["artifacts"][-1].get("unit")
            or not (t.data.get("next_action") or w.data["material"].get("continuations"))
            or j.events.get(w.ref,{}).get("kind")!="workset.committed"):
        return False
    return bool(t.ref==w.ref or row and t.ref==row.ref and any(
                d.thread==t.data["id"] and d.refs and d.refs[0]==w.ref for d in state.deferred))


def source(j,t,w,allowed):
    """Current workset must be a signed completed-unit, receipt-bound self-pause.

    No goal or reason is inferred; only actual changed, nonempty explicit
    next_action or last continuation qualifies. The receipt authenticates a
    commit association, not the literal contents of a model tool command.
    """
    if not t or not w or not set(t.domains+w.domains)<=set(allowed):
        return None
    tid=t.data["id"]
    if t.data["state"] not in ("runnable","dormant") or t.data["waiting"] or t.data.get("eligible_at") or j.get("followup",tid) or j.get("migration",tid):
        return None
    payload=_detail(j,w.ref,allowed,("workset.committed",))
    if not payload:
        return None
    facts=payload["facts"]
    event=j.events[w.ref]
    changed=set(facts.get("changed",()))
    if (facts.get("thread")!=tid or not facts.get("unit") or
            not {"status","reason"}<=changed or not changed.intersection(("next_action","continuations"))):
        return None
    revisions=_changes(payload,tid)
    saved=revisions.get("thread",{})
    if (saved.get("state")!="dormant" or not saved.get("reason") or saved.get("workset")!=w.ref
            or revisions.get("workset")!=w.data or saved.get("last_semantic")!=w.ref
            or t.data.get("next_action")!=saved.get("next_action")):
        return None
    previous=facts.get("previous")
    refs=set(parents(event,payload))
    if previous not in refs:
        return None
    before=_detail(j,previous,allowed,("thread.created","workset.committed"))
    if not before or before["facts"].get("thread")!=tid:
        return None
    prior=_changes(before,tid)
    old_t,old_w=prior.get("thread",{}),prior.get("workset",{})
    if not old_t or not old_w or old_w.get("revision")!=w.version-1:
        return None
    next_action=saved.get("next_action")
    continuation=w.data["material"].get("continuations",[])
    old_continuation=old_w["material"].get("continuations",[])
    actual=("next_action" in changed and next_action and next_action!=old_t.get("next_action") or
            "continuations" in changed and continuation and continuation[-1]!=(old_continuation[-1] if old_continuation else None))
    if not actual:
        return None
    unit=j.get("unit",facts["unit"])
    if (not unit or unit.ref not in refs or not set(unit.domains)<=set(allowed) or
            not w.data["artifacts"] or w.data["artifacts"][-1].get("unit")!=facts["unit"]):
        return None
    u=unit.data
    if (u.get("state")!="completed" or u.get("role")!="monolith" or u.get("thread")!=tid or
            u.get("revision")!=saved["revision"]-1 or u.get("grant")!=event["grant"] or u.get("epoch")!=event["epoch"]
            or u.get("manifest",{}).get("read_test") or u.get("manifest",{}).get("side_draft")):
        return None
    for ref in reversed(w.data["receipts"]):
        if ref not in refs:
            continue
        receipt=_detail(j,ref,allowed,("action.terminal",))
        if not receipt:
            continue
        r=j.events[ref]
        if (r["epoch"],r["grant"])!=(event["epoch"],event["grant"]):
            continue
        action=_changes(receipt,receipt["facts"].get("action")).get("action",{})
        if (action.get("request")==facts["unit"] and action.get("thread")==tid and action.get("role")=="monolith"
                and action.get("epoch")==event["epoch"] and action.get("grant")==event["grant"]
                and action.get("revision")==u["revision"] and action.get("state")=="finished"
                and action.get("rc")==0 and not action.get("pending") and not action.get("partial")):
            return (w.ref,ref)
    return None


def active_current(j,row,marker,proposal,t,w,allowed):
    """Explicit-source activation is current only while its exact lease owns t."""
    if not marker.get("recorded_intention"):
        return proposal.get("reason")!="revisit_recorded_continuation"
    event=j.events.get(row.ref,{}) if row else {}
    return bool(row and t and w and t.ref==row.ref and t.data["state"]=="runnable"
                and event.get("kind")=="thread.resumed" and event.get("epoch")==marker.get("epoch")
                and event.get("grant")==marker.get("grant") and event.get("seq")==marker.get("through")
                and row.data.get("active")==proposal and row.data.get("activation")==marker
                and marker.get("workset")==w.ref and
                tuple(marker["recorded_intention"])==tuple(proposal["refs"])==source(j,t,w,allowed))


def eligible(j,row,state,t,w,refs,allowed):
    """New self-pause or exact interrupted prior activation; never reason strings."""
    if t.data["state"]!="dormant":
        return False
    if t.ref==w.ref:
        return True
    tid=t.data["id"]
    if (not row or t.ref!=row.ref or not any(d.thread==tid and tuple(d.refs)==refs
                                            for d in state.deferred)):
        return False
    payload=_detail(j,t.ref,allowed,("thread.dormant",))
    if not payload:
        return False
    cursor=key("image-dmn",j.control.root)
    saved=_changes(payload,cursor).get("cursor",{})
    if (saved!=row.data or saved.get("active") or not any(d["thread"]==tid and tuple(d["refs"])==refs
                                                        for d in saved.get("deferred",()))):
        return False
    for ref in parents(j.events[t.ref],payload):
        prior=_detail(j,ref,allowed,("thread.resumed",))
        if not prior:
            continue
        active=_changes(prior,cursor).get("cursor",{})
        marker=active.get("activation",{})
        proposal=active.get("active") or {}
        event=j.events[ref]
        if (prior["facts"].get("thread")==tid and proposal.get("thread")==tid
                and event["epoch"]==marker.get("epoch") and event["grant"]==marker.get("grant")
                and event["seq"]==marker.get("through") and proposal.get("scope")==j._domain
                and proposal.get("kind") in ("wander","resume")
                and tuple(proposal.get("refs",()))==refs and tuple(marker.get("recorded_intention",()))==refs
                and marker.get("workset")==w.ref):
            return True
    return False
