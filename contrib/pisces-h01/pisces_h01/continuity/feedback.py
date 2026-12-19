"""Private communication feedback for the next Monolith input.

Read back the actual outbound step after the trusted transport outcome.
Drafts, jobs and local message publication are not delivery. No plaintext
copy is persisted in the presentation record and no reply right is created.
"""
from __future__ import annotations

from .. import experience
from ..codec import hashed, key, require, uid
from ..runtime import session
from ..store import value
from .communication import ACK
from .journal import change


def live(j,x):
    head=j.get("stream",key("segment","paired.dm",x["segment"]),required=True)
    return head.data["id"]==x["source"] and head.data["phase"] in ("final","edited")


def step(r,ref,kind):
    m=r.store.ref(ref)
    require(m["kind"]==kind and m["branch"]==r.control.root,"exchange_origin")
    return r.store.adapter.original(r.db,ref)


def product(r,x,private,*,reply_to=None,address=None):
    state=x["state"]
    item=dict(state=state,index=x.get("index",1),purpose=x.get("purpose","reply"))
    if state not in ACK:
        return item
    require(state==("sent" if private else "simulated"),"exchange_scope")
    msg=step(r,x["out"],"message")
    notice=step(r,x["notice"],"delivery")
    require(msg["source"]=="chat" and msg["from"]=="pisces" and
            msg.get("reply_to")==reply_to and (not address or msg["to"]==address) and
            hashed(msg["content"])==x.get("body_hash",x.get("digest")) and
            notice["trigger_step"]==x["out"] and notice["to"]==msg["to"] and
            notice["source"]=="slack-bridge" and notice["transport"]=="slack" and
            notice["status"]==("delivered" if private else "skipped"),"exchange_proof")
    return dict(item,step=x["out"],receipt=x["notice"],text=msg["content"])


def groups(j,grant,inv,previous=None):
    """Show each disposition in one autonomous stretch. A later part updates it."""
    grants={grant.id}
    allowed=set()
    if previous:
        # The foreground owner can name posts from the immediately preceding
        # sealed block. A model, an old reply job or a new process cannot.
        prev,ids=previous
        require(uid(prev)!=grant.id and grant.id==j.grant and ids,"feedback_scope")
        grants.add(prev)
        allowed=set(map(uid,ids))
    replies={i:r for i,r in j.items("reply").items() if r.data["grant"] in grants}
    parts={}
    for r in j.items("part").values():
        d=r.data
        if d["grant"] in grants:
            parts.setdefault(d["group"],[]).append(r)
    rows=[]
    for ident,r in replies.items():
        x=r.data
        if x.get("grouped_into") or not live(j,x):
            continue
        tail=parts.pop(key("outbound",x["grant"],x.get("unit"),"reply"),[])
        rows.append((ident,r,tail))
    for group,tail in parts.items():
        x=tail[0].data
        if x["purpose"]=="reply":
            continue  # its primary record is no longer current
        if x["purpose"]=="answer":
            follow=j.get("followup",x["thread"],required=True)
            source=replies.get(follow.data["reply"])
            if not source or not live(j,source.data):
                continue
        rows.append((group,None,tail))
    def latest(group):
        _,reply,tail=group
        return max(j.events[r.ref]["seq"] for r in ([reply] if reply else [])+tail)
    for ident,first,tail in sorted(rows,key=latest,reverse=True):
        tail.sort(key=lambda v:v.data["index"])
        records=([first] if first else [])+tail
        if records[0].data["grant"]!=grant.id:
            if not all(x.data["state"] in ACK and x.data["id"] in allowed and
                       x.data["grant"]==previous[0] and j.events[x.ref]["epoch"]==j.epoch-1
                       for x in records):
                continue
        refs=[x.ref for x in records]
        old=j.get("access","feedback."+ident)
        if old and old.data["refs"]==refs and old.data["segment"]!=inv.segment:
            continue
        yield ident,first,tail,refs


def read(j,grant,inv,previous=None):
    if (not grant.paired_dm or inv.role!="monolith" or j.get("followup",inv.thread)
            or j.control.identity.name!="pisces" or j.control.cfg["identity_scope"]!="single_user"):
        return []
    with j._mutex:
        pending=[]
        for row in groups(j,grant,inv,previous):
            pending.append(row)
            if len(pending)==3:
                break
    if not pending:
        return []
    private=grant.purpose=="private"
    network="slack" if private else "slack-sim"
    domains=["private","slack"] if private else ["synthetic"]
    items=[]
    with session(j.control,now=j.clock) as r:
        r.drain()
        require(not experience.quarantined(r.db),"identity_quarantined")
        for ident,first,tail,refs in pending:
            entry=dict(id=ident,parts=[])
            address=None
            if first:
                x=first.data
                incoming=step(r,x["incoming"],"message")
                address=x["ticket"]["address"]
                require(incoming["source"]=="chat" and incoming["from"]==address and
                        incoming["to"]=="pisces" and value(r.db,"SELECT 1 FROM messages WHERE step=? "
                        "AND account=?",(x["incoming"],experience.account_id(network,address))),
                        "feedback_account")
                entry.update(source=x["source"],incoming=x["incoming"],received=incoming["content"])
                entry["parts"].append(product(r,x,private,reply_to=x["incoming"],address=address))
            for p in tail:
                entry["parts"].append(product(r,p.data,private,address=address))
            items.append((entry,refs,domains))
    return items


def presentations(j,e,m):
    for item in m["included"]:
        if item["kind"]=="paired_feedback" and item["complete"]:
            k="feedback."+item["id"]
            old=j.get("access",k)
            if not old or old.data["refs"]!=item["refs"]:
                yield change("access",k,old,dict(request=e["request"],segment=e["segment"],
                    refs=item["refs"],hash=item["hash"],state="presented",at=j.clock()))
