"""Read explicit identity history. The cursor is an upper bound on signed sequence,
never a pathname, a bearer capability, or a second log."""
from __future__ import annotations

import unicodedata

from .. import meter
from ..codec import canonical, fields, hashed, key, one, require
from .journal import integer
from .threads import (note_source, note_withdrawals_current, presented_material,
                      superseded_impression, validate_work, workset_impression_stale)

SIZE=17_500
SCAN_LIMIT=96


def cursor(data,grant=None,default=6):
    wide=grant is not None and grant.native_history
    fields(data,(),("before","offset","limit","page_bytes","record_hash"))
    if "record_hash" in data:
        from .journal import digest
        digest(data["record_hash"])
    cap=meter.FIELD//2 if wide else SIZE
    size=integer(data.get("page_bytes",min(cap,1024**2)),1024,cap)
    limit=integer(data.get("limit",meter.PROTOCOL_ROWS if wide else default),
                  1,meter.PROTOCOL_ROWS if wide else default)
    return (integer(data.get("before",2**53-1),1),
            integer(data.get("offset",0),0,meter.OUTER_FRAME),limit,size)


def normalize(text):
    return unicodedata.normalize("NFKC", text).casefold()


def cue_terms(query):
    if query is None:
        return ()
    require(type(query) is str and query and all(ch.isprintable() for ch in query)
            and len(query.encode()) <= 512, "history_query")
    terms=tuple(normalize(query).split())
    require(0 < len(terms) <= 12, "history_query")
    return terms


def cue_text(entry):
    # Search natural-language material, not receipt IDs, timestamps or keys.
    values=[entry.get(k) for k in ("topic","goal","next_action")]
    if status := entry.get("impression_status"):
        values.append(status["cue"])
    for k,v in entry["material"].items():
        if k=="impression":
            values.extend((v["cue"],v["statement"]))
        else:
            values.extend(v if isinstance(v,list) else [v])
    return [normalize(v) for v in values if isinstance(v,str)]

def cue_matches(terms, entry, nearby=None):
    corpus=cue_text(entry)
    if all(any(term in value for value in corpus) for term in terms):
        return True
    if nearby:
        from .association import terms as association_terms
        shared=set()
        for value in corpus:
            shared.update(nearby & association_terms(value))
        return len(shared)>=2 or any(len(w)>=8 for w in shared)
    return False


def fragment(text,offset,size):
    # A JSON slice is itself escaped a second time on the response wire.
    # Never split a Unicode scalar, never return a zero-advance cursor.
    left=1
    right=min(len(text)-offset,size)
    while left<right:
        mid=(left+right+1)//2
        if len(canonical(text[offset:offset+mid]).encode())<=size:
            left=mid
        else:
            right=mid-1
    return text[offset:offset+left]


def page(result,refs,key,entry,sources,seq,offset,size=SIZE,expected=None):
    """One page covers whole entries or an explicit JSON slice of one large entry."""
    text=canonical(entry)
    if offset or len(text.encode())>size-512:
        require(offset<len(text) and (not expected or expected==hashed(entry)),"history_offset")
        if result[key]:
            return False
        chunk=fragment(text,offset,size-512)
        result.update(fragment=chunk,record_hash=hashed(entry),offset=offset,record_step=sources[0])
        refs.extend(sources)
        if offset+len(chunk)<len(text):
            result["next"]=dict(before=seq+1,offset=offset+len(chunk),record_hash=hashed(entry))
        else:
            result["next"]=dict(before=seq)
        return False
    used=result.setdefault("_bytes",len(canonical({key:[], "scope":result["scope"]}).encode())+256)
    added=len(text.encode())+1
    if used+added>size:
        return False
    result["_bytes"]=used+added
    result[key].append(entry)
    refs.extend(sources)
    return True


def finish(result,data,offset):
    result.pop("_bytes",None)
    if offset:
        require("fragment" in result,"history_cursor")
    if "next" in result:
        for k in ("limit","page_bytes"):
            if k in data:
                result["next"][k]=data[k]
    return result


def archive_impressions_live(j, proofs, pending=()):
    """A returned interpretation stays usable only within its exact source scope."""
    from .feedback import live
    from .inbox import stream_fence

    with j._mutex:
        for ref, scope in proofs.items():
            record = j.detail(ref)
            tid = record["facts"]["thread"]
            work = next(c["data"] for c in record["changes"] if c["collection"]=="workset" and c["id"]==tid)
            current = j.get("workset",tid)
            thread = j.get("thread",tid)
            follow = j.get("followup",tid)
            if (not current or not thread or not set(current.domains+thread.domains)<=set(scope["domains"])
                    or (follow.ref if follow else None)!=scope["followup"]
                    or workset_impression_stale(j,work,pending)):
                return False
            if follow:
                reply = j.get("reply",follow.data["reply"],required=True).data
                if stream_fence(key("segment","paired.dm",reply["segment"])) in pending or not live(j,reply):
                    return False
    return True


def experiences(j,grant,backend,binding,data,*,encoder=None,pending=(),impression_proofs=None):
    """Previous versions are selected from verified journal events, including closed threads."""
    from .feedback import live
    from .journal import digest
    require(grant.id==j.grant and j.control.cfg["identity_scope"]=="single_user"
            and j.control.identity.name=="pisces" and grant.paired_dm and binding,"history_scope")
    digest(binding)
    # cursor() validates the complete paging contract, including the record
    # version emitted for a fragmented entry. Filter fields stay with next.
    require(type(data) is dict,"history_query")
    query=data.get("query")
    require("query" not in data or query is not None,"history_query")
    terms=cue_terms(query)
    mode=one(data.get("match","exact"),("exact","association","semantic"))
    require("match" not in data or terms,"history_query")
    nearby=None
    if mode in ("association","semantic"):
        from .association import terms as association_terms
        nearby=association_terms(normalize(query))
    before,offset,limit,size=cursor({k:v for k,v in data.items() if k not in ("query","match")},grant)
    result=dict(scope="Explicit work and revisions, newest first. next continues a fragment or page.",
                revisions=[])
    refs=[]
    last=before
    claims={}
    with j._mutex:
        from .workset_history import Revision
        history=getattr(getattr(j,"intent_index",None),"history",None)
        require(history is not None,"history_index_unavailable")
        allowed=set(backend.domains)
        scan_next=None
        def entries():
            nonlocal scan_next
            for scanned,coord in enumerate(history.slice(before,allowed,SCAN_LIMIT+1)):
                e=j.events.get(coord.ref)
                require(type(coord) is Revision and e and e["seq"]==coord.seq
                        and tuple(e["domains"])==coord.domains
                        and e["kind"] in ("thread.created","workset.committed"),"history_index")
                if scanned>=SCAN_LIMIT:
                    scan_next=dict(before=e["seq"]+1)
                    break
                thread=coord.thread
                # Current narrowed scope and paired revocation are resolved
                # before opening the historical signed source attachment.
                tnow=j.get("thread",thread);wnow=j.get("workset",thread)
                if (not tnow or not wnow or not set(tnow.domains+wnow.domains)<=allowed):
                    continue
                follow=j.get("followup",thread)
                if follow:
                    reply=j.get("reply",follow.data["reply"],required=True).data
                    if not live(j,reply) or hashed(reply["ticket"]["address"])!=binding:
                        continue
                if offset and e["seq"]+1!=before:
                    require(False,"history_cursor")
                payload=j.detail(e["event"])
                require(payload["facts"]["thread"]==thread,"history_index")
                changes={c["collection"]:c["data"] for c in payload["changes"] if c["id"]==thread}
                w=validate_work(changes["workset"])
                t=changes["thread"]
                material=presented_material(j,w)
                item=dict(step=e["event"],thread=thread,when=e["ingested"],version=w["revision"],
                          topic=t["topic"],goal=t["goal"],next_action=t["next_action"],
                          material=material,source=note_source(w) if "note" in material else None,
                          revision_status="current" if wnow.ref==e["event"] else "historical",
                          changed=payload["facts"].get("changed",list(w["material"])))
                if "note" in w["material"] and "note" not in material:
                    item["note_withheld"]=True
                    if not note_withdrawals_current(j, w):
                        item["note_status"] = "source_withdrawn"
                if w.get("impression_claim_sources"):
                    if status := superseded_impression(j,w,pending):
                        # A current saved row may contain a superseded interpretation.
                        item["material"] = {field: value for field,value in material.items()
                                            if field != "impression"}
                        item["impression_status"] = status
                    elif impression_proofs is not None:
                        claims[e["event"]] = dict(domains=sorted(set(tnow.domains+wnow.domains)),
                                                  followup=follow.ref if follow else None)
                yield e,item
                if offset:
                    break
        selected=entries()
        semantic={}
        if mode=="semantic":
            # Explicit bounded history-page semantic lookup. No unbounded
            # history retrieval or new persisted text; use only the supplied
            # trusted local adapter on records already checked above.
            from .cognition_memory import _embed, MAX_SOURCE_CHARS
            import math
            selected=list(selected)
            vectors=_embed(encoder,[normalize(query),*(" ".join(cue_text(x))[:MAX_SOURCE_CHARS] for _,x in selected)])
            result["semantic_available"]=bool(vectors)
            if vectors:
                semantic={e["event"]:math.fsum(a*b for a,b in zip(vectors[0],v))
                          for (e,_),v in zip(selected,vectors[1:],strict=True)}
        for e,item in selected:
            if terms and not (cue_matches(terms,item,nearby) or semantic.get(e["event"],0)>=.35):
                require(not offset,"history_query_cursor")
                continue
            if len(result["revisions"])>=limit:
                result["next"]=dict(before=last)
                break
            if not page(result,refs,"revisions",item,[e["event"]],e["seq"],offset,size,data.get("record_hash")):
                if "next" not in result:
                    result["next"]=dict(before=last)
                break
            last=e["seq"]
        if scan_next is not None:
            result.setdefault("next",scan_next)
    if terms and "next" in result:
        result["next"]["query"]=query
        if mode!="exact":
            result["next"]["match"]=mode
    result = finish(result,data,offset)
    if impression_proofs is not None:
        # Only rows (including fragments) that actually left this page bind actions.
        impression_proofs.update((ref,claims[ref]) for ref in refs if ref in claims)
    return result,refs
