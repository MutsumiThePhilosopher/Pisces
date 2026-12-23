"""Compact per-thread H02 snapshot provenance.

No state mutation, new source authority or effect permission. Dynamic numeric
changes after capture do not invalidate the historical observed snapshot.
"""
from ..codec import hashed
from .grounded_motivation import feedback_ref_current

SCHEMA="pisces.h02-view/1"

def lineage(n):
    # Same verified source history permits normal numeric evolution in a
    # warm prefix. Any changed/revoked/omitted source requires a cold one.
    return hashed([n["id"],n["refs"],n.get("feedback_refs",()),n.get("prediction_refs",())])

def scope_binding(manifest):
    lineage = [part["lineage"] if part["kind"]=="h02_state" else part["hash"]
               for part in manifest.get("included",()) if part["kind"] in ("h02_state", "cwm_review")]
    if "cwm_witnesses" in manifest:
        lineage.append(hashed(manifest["cwm_witnesses"]))
    return lineage

def payload(j,ref,thread,allowed):
    e=j.events.get(ref)
    if not e or e["kind"]!="runtime.clock" or not set(e["domains"])<=set(allowed):
        return None
    if (e["epoch"],e["grant"])!=(j.epoch,j.grant):
        return None
    detail=j.detail(ref)
    if not detail["facts"].get("h02_dynamics"):
        return None
    matches=[x["data"]["state"] for x in detail["changes"] if x["collection"]=="cursor"
             and x["data"].get("schema")=="pisces.dynamics/1"]
    if len(matches)!=1:
        return None
    s=matches[0]
    n=next((x for x in s["nodes"] if x["id"]==thread),None)
    if not n:
        return None
    data=dict(schema=SCHEMA,source=ref,thread=thread,observed_at=e["ingested"],
              elapsed_active_s=s["elapsed"],
              scope="historical_estimate_not_permission",
              resource={k:s.get(k) for k in ("load","occupancy","budget_risk","disk_risk")},
              current_thread={k:n.get(k) for k in ("activation","saturation","progress",
                                                   "uncertainty","information_value")})
    return data,n

def live(g,part,thread,allowed):
    refs=part.get("refs",())
    if len(refs)!=1 or part.get("thread")!=thread:
        return False
    try:
        x=payload(g.j,refs[0],thread,allowed)
        if not x:return False
        data,n=x
        if hashed(data)!=part.get("hash") or lineage(n)!=part.get("lineage") or not g.image_cognition.fresh_refs(n["refs"],allowed):
            return False
        if any(not feedback_ref_current(g.j,r,allowed) for r in n.get("feedback_refs",())):
            return False
        if n.get("prediction_refs"):
            from .dynamics_prediction import current
            if not current(g.j,n["prediction_refs"]):return False
        return True
    except (ValueError,KeyError,TypeError):
        return False

def present(g,thread,allowed):
    if not g.dynamics or g.dynamics.degraded:
        return None
    if set(allowed)!={"synthetic"} and not (g.grant.research_inbox
            and g.j._domain=="private" and set(allowed)==set(g.grant.profiles[0].domains)):
        return None
    row=g.j.get("cursor",g.dynamics.id)
    if not row:return None
    x=payload(g.j,row.ref,thread,allowed)
    if not x:return None
    data,n=x
    part=dict(kind="h02_state",thread=thread,refs=[row.ref],hash=hashed(data),lineage=lineage(n),domains=list(row.domains))
    return (data,part) if live(g,part,thread,allowed) else None
