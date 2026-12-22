"""A bounded lexical link back to one earlier root experience.

No text, search terms or names leave this matcher. The optional broadcast
points to original local evidence, never a person, a message proposal or a
judgment. It cannot wake the scheduler by itself.
"""
from __future__ import annotations

from collections import Counter
import re

from .. import library
from ..codec import Fault, Rejected, key, parse
from ..store import value


def terms(text):
    text=text.casefold()
    result={x for x in re.findall(r"\b[a-z][a-z0-9]{4,47}\b",text) if x.isalnum()}
    for chunk in re.findall(r"[\u3400-\u9fff]{3,}",text):
        result.update(chunk[i:i+3] for i in range(len(chunk)-2))
    return result


def current(j, sid):
    """A terminal edit, gap or deletion invalidates the old pointer even after reply."""
    for row in j.items("reply").values():
        if row.data["incoming"]==sid:
            stream=j.get("stream",key("segment","paired.dm",row.data["segment"]))
            return bool(stream and stream.data["id"]==row.data["source"] and
                        stream.data["phase"] in ("final","edited") and
                        row.data["state"] in ("no_reply","sent","simulated"))
    # Event inbox messages have no reply row. They require a positive
    # binding, so they cannot fall through to the pre-v2 compatibility path.
    for row in j.items("inbox").values():
        if "received_version" in row.data and sid in row.data["observation"]["refs"]:
            return False
    # A pre-v2 message still needs a native operator attestation and visible account.
    return True


def bound_messages(j, binding, private):
    from .feedback import live, received
    from ..codec import hashed
    sources = {x.data["incoming"] for x in j.items("reply").values()
               if hashed(x.data["ticket"]["address"])==binding
               and x.data["state"] in ("no_reply","sent","simulated") and live(j,x.data)}
    if private is not None:
        sources.update(row.data["observation"]["refs"][-1]
                       for ident, row in j.items("inbox").items()
                       if received(j, ident, row, binding, private))
    return sources


def bound_current(j,sid,binding):
    if not binding:
        return current(j,sid)
    domain = getattr(j, "_domain", None)
    private = domain=="private" if domain in ("synthetic","private") else None
    return sid in bound_messages(j, binding, private)

def material(r, sql, args):
    for row in r.db.execute(sql,args):
        yield r.store.adapter.original(r.db,row["id"]),row["seq"],row["ts"]


LOOKBACK={"reflection":12,"page echo":24,"conversation":12}

def edition_version(r):
    offer=value(r.db,"SELECT id FROM events WHERE kind='library.offered' ORDER BY seq DESC LIMIT 1")
    if not offer:return None
    return r.store.adapter.original(r.db,offer)["payload"]["draft"]["sha256"]

def page_current(j,version):
    # An older pointer is never retained as current-edition evidence after the
    # actual read-only book changes. No original history scan.
    if not version:return False
    try:
        return library.digest(library.checked(j.control.identity/"library/draft.md",library.MAX_DRAFT))==version
    except (Fault,Rejected,UnicodeError,OSError):
        return False

def prior_page(r,g,kind,before,*,binding=None):
    """Bounded keyset page of original visible sources, not a second history.

    Offset is exclusive sequence. A skipped/invalid first page still permits
    continuation; one metadata lookahead never opens an attachment. Reading
    echoes are checked against the current operator edition. Conversation
    advances only through the same verified account and current source.
    """
    root=r.control.root
    if kind not in LOOKBACK:
        raise ValueError("native source kind")
    limit=LOOKBACK[kind]
    if kind=="reflection":
        sql="""SELECT * FROM steps WHERE branch=? AND visible AND seq<?
               AND kind IN ('thought','observation') ORDER BY seq DESC LIMIT ?"""
        args=(root,before,limit+1)
    elif kind=="page echo":
        if r.control.identity.name!="pisces" or r.cfg["identity_scope"]!="single_user":
            return [],None
        offer=value(r.db,"SELECT id FROM events WHERE kind='library.offered' ORDER BY seq DESC LIMIT 1")
        if not offer:return [],None
        meta=r.store.adapter.original(r.db,offer)["payload"]["draft"]
        sql="""SELECT * FROM steps WHERE branch=? AND visible AND seq<?
               AND kind='shell-output' ORDER BY seq DESC LIMIT ?"""
        args=(root,before,limit+1)
    else:
        if (not g.grant.paired_dm or r.control.identity.name!="pisces"
                or r.cfg["identity_scope"]!="single_user"):
            return [],None
        network="slack" if g.grant.purpose=="private" else "slack-sim"
        if value(r.db,"SELECT count(*) FROM accounts WHERE visible")!=1:
            return [],None
        sql="""SELECT s.* FROM steps s JOIN messages m ON m.step=s.id
               JOIN accounts a ON a.id=m.account WHERE s.branch=? AND s.visible AND s.seq<?
               AND s.kind='message' AND a.visible AND a.network=? AND NOT EXISTS
               (SELECT 1 FROM relations x WHERE x.message=m.step AND NOT active)
               ORDER BY s.seq DESC LIMIT ?"""
        args=(root,before,network,limit+1)
    rows=list(r.db.execute(sql,args))
    following=rows[limit-1]["seq"] if len(rows)>limit else None
    output=[]
    body=None
    # For exact paired explicit lookup and older automatic pages, a pre-v2
    # source without a matching live inbox or reply record is not imported.
    replies=None
    if kind=="conversation" and binding:
        replies=bound_messages(g.j, binding, g.grant.purpose=="private")
    for meta_row in rows[:limit]:
        sid=meta_row["id"]
        if replies is not None and sid not in replies:
            continue  # no unauthorized old native detail reads
        row=r.store.adapter.original(r.db,sid);seq,ts=meta_row["seq"],meta_row["ts"]
        if kind=="reflection":
            if row.get("source")=="monolith" and type(row.get("content")) is str:
                output.append((kind,sid,row["content"],seq,ts,"historical_native_observation"))
        elif kind=="page echo":
            if row.get("exit")!=0 or type(row.get("stdout")) is not str:continue
            try:
                returned=parse(row["stdout"],16384)
                if not isinstance(returned,dict):continue
                if body is None:
                    body=library.checked(r.control.identity/"library/draft.md",library.MAX_DRAFT)
                    if library.index(body)!=meta:
                        return [],None
                if type(returned.get("page")) is int:
                    verified=returned==library.page(body,str(returned["page"]))
                elif type(returned.get("offset")) is int and type(returned.get("end")) is int:
                    a,b=returned["offset"],returned["end"]
                    verified=0<=a<b<=len(body) and returned==library.passage(body,a,b)
                else:
                    verified=False
                if verified:
                    output.append((kind,sid,returned["text"],seq,ts,"historical_echo_current_edition"))
            except (Rejected,UnicodeError,OSError):
                continue
        elif (row.get("source")=="chat" and row.get("to")=="pisces" and
              type(row.get("content")) is str and (replies is not None or current(g.j,sid))):
            output.append((kind,sid,row["content"],seq,ts,"historical_live_paired_source"))
    return output,following


def common_pointer(g,item):
    """Read-only authority for one native pointer on the synthetic common board.

    No new fact root is inferred from an opaque UUID. Open actual root-visible
    source and trigger via existing projection/original readers, enforce typed
    origin and same local proof, and preserve stricter edition/pairing checks.
    """
    from ..codec import uid
    from ..runtime import session
    from .. import experience
    j=g.j
    try:
        if not g.common_attention or g.grant.purpose!="synthetic" or j._domain!="synthetic":
            return False
        if item["kind"]!="association":return False
        refs=item["refs"];data=item["data"]
        origin=data["origin"]
        expected={"origin","basis","local","scope","revision_status"}
        if origin=="page echo":expected.add("edition_version")
        if (origin not in LOOKBACK or set(data)!=expected or len(refs)!=2 or refs[0]==refs[1]
                or not all(uid(x) for x in refs) or any(ref in j.events for ref in refs)
                or item["target"]!=key("native","association",data)
                or data["local"]!="traj show "+refs[0] or data["basis"]!="lexical overlap only"
                or data["scope"]!="private, untrusted, optional"):
            return False
        binding=getattr(g.compiler,"pair_digest",None) if origin=="conversation" else None
        if origin=="conversation" and (not binding or not bound_current(j,refs[0],binding)):
            return False
        if origin=="page echo" and not page_current(j,data.get("edition_version")):
            return False
        # This is the existing scoped runtime projection, not direct raw log
        # traversal. Limit the optional verification wait; a busy/malformed
        # source must not force the whole owner to stop.
        with session(j.control,now=j.clock,timeout=.3) as r:
            r.drain()
            if experience.quarantined(r.db):return False
            src=r.store.ref(refs[0]);trigger=r.store.ref(refs[1])
            if (src["branch"]!=j.control.root or trigger["branch"]!=j.control.root
                    or src["seq"]>=trigger["seq"]
                    or trigger["kind"] not in ("thought","observation","action")):
                return False
            observed=r.store.adapter.original(r.db,refs[1])
            if observed.get("source")!="monolith" or type(observed.get("content")) is not str:
                return False
            if origin=="page echo" and edition_version(r)!=data["edition_version"]:
                return False
            page,_=prior_page(r,g,origin,src["seq"]+1,binding=binding)
            matching=[x for x in page if x[1]==refs[0] and x[5]==data["revision_status"]]
            if len(matching)!=1:return False
            overlap=terms(matching[0][2])&terms(observed["content"])
            return len(overlap)>=2 or any(len(x)>=8 for x in overlap)
    except (Fault,Rejected,KeyError,TypeError,AttributeError,ValueError,OSError):
        return False

def prior(r,g,before):
    # Preserve the previous recent-only interface for diagnostic ablations.
    for kind in LOOKBACK:
        page,_=prior_page(r,g,kind,before)
        for item in page:
            yield item[:5]

def link(r,g,build,pages=None):
    # No provider calls or raw model internals. Work from explicit records only.
    recent=list(material(r,"""SELECT * FROM steps WHERE branch=? AND visible AND
            kind IN ('thought','observation','action','final','shell-output','message')
            ORDER BY seq DESC LIMIT 20""",(r.control.root,)))
    if len(recent)<20:
        return
    thoughts=[(row["step_id"],terms(row["content"])) for row,seq,ts in recent
              if row.get("source")=="monolith" and row["type"] in ("thought","observation","action")
              and type(row.get("content")) is str]
    if not thoughts:
        return
    # A repeated foreground term makes a poor bridge. Shared uncommon words
    # can connect otherwise different experiences. One item competes on merit.
    before=recent[-1][1]
    pool=[]
    seen=set()
    for kind in LOOKBACK:
        binding=getattr(getattr(g,"compiler",None),"pair_digest",None) if kind=="conversation" else None
        current_page,next_before=prior_page(r,g,kind,before,binding=binding)
        candidates=list(current_page)
        # Use ordinary existing attention opportunities only. No new daemon,
        # model call, raw full-history scan or additional election.
        if pages is not None and next_before is not None and (kind!="conversation" or binding):
            after=min(pages.get(kind,next_before),next_before)
            older,following=prior_page(r,g,kind,after,binding=binding)
            candidates.extend(older)
            pages[kind]=following if following is not None else next_before
        elif pages is not None:
            pages.pop(kind,None)
        for origin,sid,text,seq,ts,status in candidates:
            if sid not in seen:
                pool.append((origin,sid,terms(text),seq,ts,status))
                seen.add(sid)
    # If an older-page pointer won the existing board, don't drop it solely
    # because the next incremental page moves elsewhere. Reopen only that
    # single currently selected source through the same source-specific proof.
    workspace=getattr(getattr(g,"compiler",None),"workspace",None)
    board=g.j.get("cursor","board")
    if workspace and board and pages is not None:
        triggers={x for x,_ in thoughts[:3]}
        for ident in board.data["selected"]:
            row=g.j.get("workspace",ident)
            if not row or row.data["content"]["kind"]!="association":continue
            item=row.data["content"];sid,trigger=item["refs"]
            kind=item["data"]["origin"]
            if sid in seen or trigger not in triggers or kind not in LOOKBACK:continue
            if not workspace.alive(row,ident):continue
            seq=value(r.db,"SELECT seq FROM steps WHERE branch=? AND id=? AND visible",(r.control.root,sid))
            if seq is None:continue
            binding=getattr(g.compiler,"pair_digest",None) if kind=="conversation" else None
            if kind=="conversation" and not binding:continue
            records,_=prior_page(r,g,kind,seq+1,binding=binding)
            for origin,ref,text,at,ts,status in records:
                if ref==sid:
                    pool.append((origin,ref,terms(text),at,ts,status));seen.add(ref)
                    break
            break
    freq=Counter(w for _,words in thoughts for w in words)
    for _,_,words,_,_,_ in pool:
        freq.update(words)
    best=None
    for kind,sid,words,seq,ts,status in pool:
        for trigger,present in thoughts[:3]:
            shared=[w for w in words & present if freq[w]<=3]
            if len(shared)<2 and not any(len(w)>=8 for w in shared):
                continue
            data=dict(origin=kind, basis="lexical overlap only", local="traj show "+sid,
                      scope="private, untrusted, optional",revision_status=status)
            if kind=="page echo":data["edition_version"]=edition_version(r)
            score=round(.31+.012*min(len(shared),5),3)
            proposal=build("association",data,[sid,trigger],ts,score)
            old=g.j.get("workspace",proposal["id"])
            if old and old.data["until"]<=g.j.clock():
                continue
            rank=(score,seq)
            if best is None or rank>best[0]:
                best=rank,proposal
    if best:
        yield best[1]
