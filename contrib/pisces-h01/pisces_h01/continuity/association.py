"""A bounded lexical link back to one earlier root experience.

No text, search terms or names leave this matcher. The optional broadcast
points to original local evidence, never a person, a message proposal or a
judgment. It cannot wake the scheduler by itself.
"""
from __future__ import annotations

from collections import Counter
import re

from .. import library
from ..codec import Rejected, key, parse
from ..store import value


def terms(text):
    text=text[:4096].casefold()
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
    # A pre-v2 message still needs a native operator attestation and visible account.
    return True


def material(r, sql, args):
    for row in r.db.execute(sql,args):
        if row["stop"]-row["start"]<=32768:
            yield r.store.adapter.original(r.db,row["id"]),row["seq"],row["ts"]


def prior(r,g,before):
    root=r.control.root
    # Independent finite lookbacks so one prolific kind does not exhaust all slots.
    for row,seq,ts in material(r,"""SELECT * FROM steps WHERE branch=? AND visible AND seq<?
            AND kind IN ('thought','observation') ORDER BY seq DESC LIMIT 12""",(root,before)):
        if row.get("source")=="monolith" and type(row.get("content")) is str:
            yield "reflection",row["step_id"],row["content"],seq,ts
    if r.control.identity.name!="pisces" or r.cfg["identity_scope"]!="single_user":
        return
    offer=value(r.db,"SELECT id FROM events WHERE kind='library.offered' ORDER BY seq DESC LIMIT 1")
    if offer:
        body=None
        meta=r.store.adapter.original(r.db,offer)["payload"]["draft"]
        for row,seq,ts in material(r,"""SELECT * FROM steps WHERE branch=? AND visible AND seq<?
                AND kind='shell-output' ORDER BY seq DESC LIMIT 24""",(root,before)):
            if row.get("exit")!=0 or type(row.get("stdout")) is not str:
                continue
            try:
                page=parse(row["stdout"],16384)
                if not isinstance(page,dict) or type(page.get("page")) is not int:
                    continue
                if body is None:
                    body=library.checked(r.control.identity/"library/draft.md",library.MAX_DRAFT)
                    if library.index(body)!=meta:
                        break
                if page==library.page(body,str(page["page"])):
                    yield "page echo",row["step_id"],page["text"],seq,ts
            except (Rejected,UnicodeError,OSError):
                continue
    if not g.grant.paired_dm:
        return
    network="slack" if g.grant.purpose=="private" else "slack-sim"
    if value(r.db,"SELECT count(*) FROM accounts WHERE visible")!=1:
        return
    for row,seq,ts in material(r,"""SELECT s.* FROM steps s JOIN messages m ON m.step=s.id
            JOIN accounts a ON a.id=m.account WHERE s.branch=? AND s.visible AND s.seq<?
            AND s.kind='message' AND a.visible AND a.network=? AND NOT EXISTS
            (SELECT 1 FROM relations x WHERE x.message=m.step AND NOT active)
            ORDER BY s.seq DESC LIMIT 12""",(root,before,network)):
        if (row.get("source")=="chat" and row.get("to")=="pisces" and
                type(row.get("content")) is str and current(g.j,row["step_id"])):
            yield "conversation",row["step_id"],row["content"],seq,ts


def link(r,g,build):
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
    pool=[(kind,sid,terms(text),seq,ts) for kind,sid,text,seq,ts in prior(r,g,recent[-1][1])]
    freq=Counter(w for _,words in thoughts for w in words)
    for _,_,words,_,_ in pool:
        freq.update(words)
    best=None
    for kind,sid,words,seq,ts in pool:
        for trigger,present in thoughts[:3]:
            shared=[w for w in words & present if freq[w]<=3]
            if len(shared)<2 and not any(len(w)>=8 for w in shared):
                continue
            data=dict(origin=kind, basis="lexical overlap only", local="traj show "+sid,
                      scope="private, untrusted, optional")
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
