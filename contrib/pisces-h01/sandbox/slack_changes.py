"""A sampled, overlapping Slack history page in one authorized direct conversation.

The working cursor contains timestamps, revision clocks and keyed fingerprints.
Text is neither a cursor nor an identifier. An absent row is never a deletion.
A signed input must exist before the corresponding cursor can be advanced.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import os

from pisces_h01.codec import Rejected, canonical, fields, number, one, require
from . import slack_api as api, slack_gate as gate, slack_pair

LIMIT=15
DELETE="The service marked a previously observed message as deleted."
UNAVAILABLE="A paired message is unavailable in plain text."


def micros(stamp):
    return int(api.timestamp(stamp).replace(".",""))


@dataclass(frozen=True)
class Revision:
    stamp: str
    when: str
    phase: str
    body: str

    def provenance(self,binding):
        return dict(segment=api.exchange_id(binding,self.stamp),
                    revision=(2*micros(self.when)+int(self.phase=="deleted")
                              if self.phase!="final" else 1),
                    phase=self.phase)

    def index(self,seed):
        digest=hmac.new(seed,canonical([self.stamp,self.when,self.phase,self.body]).encode(),
                        hashlib.sha256).hexdigest()
        return dict(at=self.when,phase=self.phase,digest=digest)


def message(row,binding,seen,oldest,now):
    require(type(row) is dict,"history_row")
    room=binding["channel"]
    def bound(x):
        return (x.get("channel",room)==room and x.get("team",binding["team"])==binding["team"]
                and x.get("channel_type","im")=="im")
    if row.get("type")!="message" or not bound(row):
        return
    if row.get("subtype") in ("message_deleted","tombstone"):
        original=row.get("deleted_ts",row.get("ts"))
        if type(original) is not str or original not in seen:
            return
        prior=row.get("previous_message",{})
        if (type(prior) is not dict or not bound(prior) or
                prior.get("user",binding["peer"])!=binding["peer"] or
                prior.get("ts",original)!=original or
                row.get("user",binding["peer"])!=binding["peer"]):
            return
        before=seen[original]["at"]
        when=row.get("event_ts",row.get("ts",original))
        api.timestamp(when)
        if original>oldest and float(when)<=now+2:
            # A service tombstone can carry only the original timestamp. Its state
            # is explicit, but no deletion time can be inferred from that value.
            return Revision(original,max(when,before),"deleted",DELETE)
        return
    if row.get("subtype")=="message_changed":
        row=row.get("message")
        if type(row) is not dict or "edited" not in row:
            return
    if (not bound(row) or row.get("user")!=binding["peer"] or row.get("type")!="message"
            or any(k in row for k in ("bot_id","app_id","bot_profile","thread_ts","subtype",
                "hidden","is_ephemeral","message","reply_broadcast","icons","username","parent_user_id"))):
        return
    original=api.timestamp(row.get("ts"))
    if original<=oldest or float(original)>now+2:
        return
    when=original
    phase="final"
    if "edited" in row:
        edit=row["edited"]
        if type(edit) is not dict or edit.get("user")!=binding["peer"]:
            return
        when=api.timestamp(edit.get("ts"))
        require(when>=original and float(when)<=now+2,"edit_time")
        phase="edited"
    try:
        require(not any(k in row for k in ("files","attachments","metadata")),"plain_text_only")
        text=api.safe_text(row.get("text"))
    except Rejected:
        text,phase=UNAVAILABLE,"gap"
    return Revision(original,when,phase,text)


def fetch(ex,pairing,after,seen,start,*,active=None):
    # A cursor can outlive a controller within one approved span. Never use
    # the cumulative billing origin to grant access to earlier messages.
    now=ex.store.clock()
    if active is None:
        active=start
    else:
        from .period_span import MAXIMUM
        require(type(active) is int and type(start) is int and start<=active
                and now-start<MAXIMUM,"period_stopped")
    require(type(active) is int and 0<=now-active<10800,"period_stopped")
    floor=max(pairing["after"],f"{start}.000000")
    # The newest few peer messages may be returned in a revised form. Do not
    # fetch material from a prior pairing or a prior authorized period.
    oldest=floor
    if seen:
        seconds,sub=divmod(micros(min(seen))-1,1000000)
        oldest=max(oldest,f"{seconds}.{sub:06d}")
    else:
        oldest=max(oldest,after)
    ex.check()
    retry=ex.root/"retry-after"
    if os.path.lexists(retry):
        require(now>=number(ex.store.read(retry)["until"]),"cooldown")
    ex.rate("poll",gate.INTERNAL_POLL)
    try:
        res,_=ex.store.rpc(pairing["token"],"conversations.history",
                   dict(channel=ex.binding["channel"],oldest=oldest,inclusive=False,
                        limit=LIMIT,include_all_metadata=False))
    except api.RateLimited as e:
        slack_pair.atomic(retry,canonical(dict(until=ex.store.clock()+e.delay)).encode())
        raise
    rows=res.get("messages")
    require(res.get("ok") is True and type(rows) is list and len(rows)<=LIMIT,"history_page")
    # Do not declare a contiguous page if a burst may have exceeded it. It
    # is safe to overlap an earlier, acknowledged window on a full page.
    if res.get("has_more") or (res.get("response_metadata") or {}).get("next_cursor"):
        require(len(rows)==LIMIT and any(type(x) is dict and x.get("ts") in seen
                              for x in rows),"history_gap")
    found={}
    for row in rows:
        x=message(row,ex.binding,seen,oldest,ex.store.clock())
        if not x or x.stamp<=after and x.stamp not in seen:
            continue
        old=seen.get(x.stamp)
        if old:
            if old["phase"]=="deleted" or x.when<old["at"]:
                continue
            if x.when==old["at"] and x.phase!="deleted":
                require(hmac.compare_digest(old["digest"],x.index(ex.seed)["digest"]),
                        "revision_conflict")
                continue
        require(x.stamp not in found or x==found[x.stamp],"duplicate_identity")
        found[x.stamp]=x
    return sorted(found.values(),key=lambda x:(x.stamp,x.when))


def observe(ex,pairing,start,inbox,before,durable,*,active=None):
    path=ex.root/"cursor"
    cursor=ex.store.read(path) if os.path.lexists(path) else {"after":pairing["after"]}
    after=max(pairing["after"],api.timestamp(cursor["after"]))
    seen=cursor.get("seen",{}) if cursor.get("from")==start else {}
    require(type(seen) is dict and len(seen)<=LIMIT,"history_page")
    for stamp,v in seen.items():
        fields(v,("at","phase","digest"))
        require(api.timestamp(stamp)<=after and api.timestamp(v["at"])>=stamp,"cursor_order")
        one(v["phase"],("final","edited","deleted","gap"))
    inbox.last_attempt=ex.elapsed()
    items=fetch(ex,pairing,after,seen,start,active=active)
    if not items:
        return
    require(inbox.current(ex.store,fresh=True)==pairing,"binding_changed")
    before()
    result=None
    for x in items:
        ex.check()
        info=x.provenance(ex.binding)
        nonce=(info["segment"] if x.phase=="final" else api.exchange_id(
                        ex.binding,canonical([x.stamp,x.when,x.phase])))
        ticket=gate.ticket(dict(address=gate.address(ex.seed,ex.binding),instance=nonce,
                            kind="reply",real=ex.real),ex.real)
        durable(ticket,x.body,micros(x.when)//1000,info)
        ex.check()
        seen[x.stamp]=x.index(ex.seed)
        seen={k:seen[k] for k in sorted(seen)[-LIMIT:]}
        after=max(x.stamp,after)
        slack_pair.atomic(path,canonical({"after":after,"from":start,"seen":seen}).encode())
        result=ticket,x.body
    return result
