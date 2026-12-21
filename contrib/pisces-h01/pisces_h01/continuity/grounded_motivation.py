"""Synthetic research only: narrow evidence provenance, not learned semantics."""
import json
from ..codec import key, hashed
from .journal import parents


def observation(j, ref, allowed):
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
    if not current or current.ref!=ref or not head or head.data["id"]!=entry["id"] or o["phase"]!="final" or o["coverage"]!="covered" or o["source"]=="paired.dm":
        return None
    return o,set(parents(e,detail))


def covered_feedback(j,row,active,marker,service,check_refs,allowed):
    """Positive observed change is not semantic success; absence is UNKNOWN."""
    if not row or not isinstance(check_refs,(tuple,list)) or len(check_refs)!=2 or len(set(check_refs))!=2:
        return "unknown",()
    a,b=check_refs
    ea,eb,end=(j.events.get(r,{}) for r in (a,b,service))
    activation=j.events.get(row.ref,{})
    if not (end.get("kind")=="focus.yielded" and set(end["domains"])<=set(allowed)
            and (end["epoch"],end["grant"])==(marker.get("epoch"),marker.get("grant"))
            and marker["through"]==activation.get("seq")
            and ea.get("seq",2**53)<=marker["through"]<eb.get("seq",0)<=end.get("seq",0)):
        return "unknown",()
    payload=j.detail(service)
    rows=[c["data"] for c in payload["changes"] if c["collection"]=="service"]
    if (payload["facts"].get("thread")!=active["thread"] or payload["facts"].get("role")!="monolith"
            or len(rows)!=1 or rows[0].get("thread")!=active["thread"]
            or rows[0].get("role")!="monolith" or rows[0].get("state")!="closed"
            or rows[0].get("owner")!=marker.get("epoch") or rows[0].get("reason")!="local_final"
            or rows[0].get("code")!=0 or rows[0].get("errors")!=[]):
        return "unknown",()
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
        return "unknown",()
    aa,bb=observation(j,a,allowed),observation(j,b,allowed)
    if not aa or not bb:
        return "unknown",()
    oa,ra=aa
    ob,rb=bb
    if not (oa["source"]==ob["source"]=="synthetic.h02-check" and oa["segment"]!=ob["segment"]
            and oa["threads"]==ob["threads"]==[active["thread"]] and {row.ref,a,acquired[0]}<=rb):
        return "unknown",()
    try:
        x,y=json.loads(oa["content"]),json.loads(ob["content"])
    except (ValueError,TypeError):
        return "unknown",()
    if not all(type(z) is dict and set(z)=={"target","value_digest"} and z["target"]==active["id"]
               and type(z["value_digest"]) is str and len(z["value_digest"])==64
               and all(c in "0123456789abcdef" for c in z["value_digest"]) for z in (x,y)):
        return "unknown",()
    return ("unchanged" if x==y else "useful"),(a,b)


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
