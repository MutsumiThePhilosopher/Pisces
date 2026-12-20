"""Read explicit identity history. The cursor is an upper bound on signed sequence,
never a pathname, a bearer capability, or a second log."""
from __future__ import annotations

import unicodedata

from .. import meter
from ..codec import canonical, fields, hashed, one, require
from .journal import integer
from .threads import note_source, validate_work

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


def cue_matches(terms, entry, nearby=None):
    # Search natural-language material, not receipt IDs, timestamps or keys.
    values=[entry.get(k) for k in ("topic","goal","next_action")]
    for k,v in entry["material"].items():
        if k=="impression":
            values.extend((v["cue"],v["statement"]))
        else:
            values.extend(v if isinstance(v,list) else [v])
    corpus=[normalize(v) for v in values if isinstance(v,str)]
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


def experiences(j,grant,backend,binding,data):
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
    mode=one(data.get("match","exact"),("exact","association"))
    require("match" not in data or terms,"history_query")
    nearby=None
    if mode=="association":
        from .association import terms as association_terms
        nearby=association_terms(normalize(query))
    before,offset,limit,size=cursor({k:v for k,v in data.items() if k not in ("query","match")},grant)
    result=dict(scope="Explicit work and revisions, newest first. next continues a fragment or page.",
                revisions=[])
    refs=[]
    last=before
    with j._mutex:
        events=(j.events[k] for k in reversed(j.order) if j.events[k]["seq"]<before
                and j.events[k]["kind"] in ("workset.committed","thread.created"))
        for scanned,e in enumerate(events):
            if terms and not offset and scanned>=SCAN_LIMIT:
                if "next" not in result:
                    result["next"]=dict(before=e["seq"]+1)
                break
            if not set(e["domains"])<=set(backend.domains):
                continue
            payload=j.detail(e["event"])
            thread=payload["facts"]["thread"]
            # Conversation-specific questions are visible only while their
            # paired input is still live. No transfer to another pairing.
            follow=j.get("followup",thread)
            if follow:
                reply=j.get("reply",follow.data["reply"],required=True).data
                if not live(j,reply) or hashed(reply["ticket"]["address"])!=binding:
                    continue
            if offset and e["seq"]+1!=before:
                require(False,"history_cursor")
            changes={c["collection"]:c["data"] for c in payload["changes"] if c["id"]==thread}
            w=validate_work(changes["workset"])
            t=changes["thread"]
            item=dict(step=e["event"],thread=thread,when=e["ingested"],version=w["revision"],
                      topic=t["topic"],goal=t["goal"],next_action=t["next_action"],
                      material=w["material"],source=note_source(w),
                      changed=payload["facts"].get("changed",list(w["material"])))
            if terms and not cue_matches(terms,item,nearby):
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
    if terms and "next" in result:
        result["next"]["query"]=query
        if mode!="exact":
            result["next"]["match"]=mode
    return finish(result,data,offset),refs
