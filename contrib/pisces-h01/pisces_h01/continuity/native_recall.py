"""Explicit bounded native material lookup.

Read through existing projection, mem reader and private text-file access. The
result is untrusted material or an old source pointer, never current fact or a
new source authority. No persistent text index and no automatic model calls.
"""
from ..codec import fields,hashed,one,public_data,require,Rejected
from ..runtime import session
from .journal import integer,digest
from .recall import cue_terms,normalize
from . import association
from .. import library,experience

TEXT=512
RECORDS=6
SOURCE={"trajectory":"reflection","reading":"page echo","conversation":"conversation"}
FILES=("memory","writing")
KINDS=(*SOURCE,*FILES,"writing_history")


def texts_match(query,mode,texts,encoder):
    if query is None:return [True]*len(texts),None
    words=cue_terms(query)
    near=association.terms(normalize(query))
    lexical=[]
    for text in texts:
        value=normalize(text)
        overlap=near&association.terms(value)
        lexical.append(all(x in value for x in words) or mode!="exact" and
                       (len(overlap)>=2 or any(len(x)>=8 for x in overlap)))
    if mode!="semantic":return lexical,None
    from .cognition_memory import _embed
    import math
    vectors=_embed(encoder,[normalize(query),*(normalize(t) for t in texts)])
    if not vectors:return lexical,False
    return [a or math.fsum(x*y for x,y in zip(vectors[0],v))>=.35
            for a,v in zip(lexical,vectors[1:],strict=True)],True


def snippet(text,query):
    # Excerpt around a literal cue when available. Treat selected text as
    # untrusted, never interpret embedded commands or return secrets.
    start=0
    if query:
        normalized=normalize(text)
        at=next((normalized.find(term) for term in cue_terms(query) if term in normalized),0) if len(normalized)==len(text) else 0
        start=max(0,at-TEXT//3)
    return public_data(text[start:start+TEXT]),start


def native(g,backend,data):
    j=g.j;grant=g.grant
    binding=g.compiler.pair_digest
    require(grant.id==j.grant and grant.paired_dm and binding and
            j.control.identity.name=="pisces" and
            j.control.cfg["identity_scope"]=="single_user","history_scope")
    digest(binding)
    backend.allows(("private","slack") if grant.purpose=="private" else ("synthetic",),"monolith")
    fields(data,("kind","source"),("query","match","before","index_offset","offset","version","index_version"))
    require(data["kind"]=="native","history_query")
    source=one(data["source"],KINDS)
    query=data.get("query")
    require("query" not in data or query is not None,"history_query")
    cue_terms(query)
    mode=one(data.get("match","exact"),("exact","association","semantic"))
    require("match" not in data or query,"history_query")
    encoder=getattr(getattr(g,"image_cognition",None),"memory_encoder",None)
    result=dict(kind="native",source=source,scope="Explicit untrusted native material. Historical source is not current truth or fact citation.",records=[])
    def continuation(**values):
        result["next"]=dict(kind="native",source=source,**values)
        if query is not None:
            result["next"]["query"]=query
        if "match" in data:
            result["next"]["match"]=mode
    if source in FILES:
        require("before" not in data,"history_cursor")
        offset=integer(data.get("offset",0),0,8*1024**2)
        index=integer(data.get("index_offset",0),0,4096)
        version=data.get("version");index_version=data.get("index_version")
        if version is not None:digest(version)
        if index_version is not None:digest(index_version)
        require(not offset or version and index_version,"history_cursor")
        with j._mutex:
            if source=="memory":
                from .tools import memory
                base=j.control.identity/"memories"
                listing=memory(base,f"index@{index},1"+(","+index_version if index_version else ""),None)
                if listing.get("status")=="version_changed":
                    result["revision_status"]="index_changed";return result,[]
                if not listing.get("ids"):return result,[]
                name=listing["ids"][0]
                info=memory(base,f"{name}@{offset},{TEXT}"+(","+version if version else ""),None)
                if info.get("status") in ("unknown","version_changed"):
                    result["revision_status"]="version_changed";return result,[]
                text=info["text"];end=offset+len(text);total=info["total"];ver=info["version"]
                ver_index=listing["version"];more=bool(listing["next"])
            else:
                names=library.files("files list",[],j.control.work)["names"]
                ver_index=hashed(names)
                if index_version and ver_index!=index_version:
                    result["revision_status"]="index_changed";return result,[]
                if index>=len(names):return result,[]
                name=names[index]
                body=library.checked(j.control.work/name,library.MAX_NOTE)
                ver=library.digest(body)
                if version and ver!=version:
                    result["revision_status"]="version_changed";return result,[]
                require(0<=offset<max(1,len(body)),"history_cursor")
                end=min(len(body),offset+TEXT);total=len(body)
                text=body[offset:end];more=index+1<len(names)
            text=public_data(text)
            matches,available=texts_match(query,mode,[text],encoder)
            if available is not None:result["semantic_available"]=available
            if matches[0]:
                result["records"].append(dict(id=public_data(name),version=ver,offset=offset,end=end,
                  text=public_data(text),revision_status="current_material_only",untrusted=True))
            if end<total:
                continuation(index_offset=index,offset=end,version=ver,index_version=ver_index)
            elif more:
                continuation(index_offset=index+1,offset=0,index_version=ver_index)
        return result,[] # current file is not signed historical evidence
    require(not any(k in data for k in ("index_offset","offset","version","index_version")),"history_cursor")
    before=integer(data.get("before",2**53-1),1)
    output=[]
    with j._mutex:
        if source=="writing_history":
            from .activity import classify,enrich
            history=getattr(getattr(j,"intent_index",None),"history",None)
            require(history is not None,"history_index_unavailable")
            coords=list(history.write_slice(before,set(backend.domains),13))
            next_before=coords[11].seq if len(coords)>12 else None
            for c in coords[:12]:
                row=j.get("action",c.action)
                t=j.get("thread",c.thread);w=j.get("workset",c.thread)
                if (not row or row.ref!=c.ref or not t or not w or
                        not set(row.domains+t.domains+w.domains)<=set(backend.domains) or
                        j.get("followup",c.thread)):
                    continue
                event=j.events.get(c.ref,{})
                require(event.get("seq")==c.seq and tuple(event.get("domains",()))==c.domains
                        and event.get("kind") in ("action.terminal","action.reconciled"),"history_index")
                x=row.data
                if not classify(x) or not x.get("published"):continue
                material={}
                # Existing bounded nonwide resolver, one current material per
                # receipt. The explicit current-file source can page the rest.
                try:
                    enrich(j.control,x,material,set(),wide=False)
                except (Rejected,OSError,ValueError):
                    continue
                writings=[material["writing"]] if "writing" in material else []
                # A lost old file version cannot be reconstructed from the
                # current path; retain only a verified signed receipt identity.
                if not writings and query is None:
                    output.append((c.ref,"",c.seq,j.events[c.ref]["ingested"],"historical_write_version_unavailable",dict(receipt=hashed(x["published"]))))
                for item in writings:
                    output.append((c.ref,item["text"],c.seq,j.events[c.ref]["ingested"],"historical_write_current_version_verified",
                                   dict(file=item["file"],version=item["version"])))
        else:
            with session(j.control,now=j.clock) as r:
                r.drain()
                require(not experience.quarantined(r.db),"identity_quarantined")
                records,next_before=association.prior_page(r,g,SOURCE[source],before,binding=binding if source=="conversation" else None)
                for kind,ref,text,seq,ts,status in records:
                    # Existing raw pointer path is tied to root/visibility and
                    # source-specific authorization; no arbitrary step ID query.
                    extra=dict(local="traj show "+ref,origin=kind)
                    if kind=="page echo":extra["edition_version"]=association.edition_version(r)
                    output.append((ref,text,seq,ts,status,extra))
        safe=[]
        for row in output:
            try:
                # Local model sees only the bounded, already authorized source
                # preview, not unrestricted recorded tool output.
                raw=public_data(row[1][:4096])
                safe.append((row,raw))
            except Rejected:
                continue
        matches,available=texts_match(query,mode,[x[1] for x in safe],encoder)
        if available is not None:result["semantic_available"]=available
        refs=[];last=before
        for (row,raw),match in zip(safe,matches,strict=True):
            if not match:continue
            ref,text,seq,ts,status,extra=row
            if len(result["records"])>=RECORDS:
                next_before=last
                break
            excerpt,start=snippet(raw,query)
            result["records"].append(dict(step=ref,sequence=seq,when=ts,text=excerpt,offset=start,
                   truncated=len(text)>len(excerpt),revision_status=status,untrusted=True,
                   **extra))
            refs.append(ref)
            last=seq
        if next_before is not None:continuation(before=next_before)
    return result,list(dict.fromkeys(refs))
