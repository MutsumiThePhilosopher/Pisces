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
from .inbox import PAIRED_EVIDENCE_SCOPE, paired_evidence
from .journal import change


def live(j,x):
    head=j.get("stream",key("segment","paired.dm",x["segment"]),required=True)
    return head.data["id"]==x["source"] and head.data["phase"] in ("final","edited")


def received(j, ident, row, binding, private):
    """Only live observations from the verified pair are history entries."""
    from .inbox import event_scope
    data = row.data
    if "received_version" not in data:
        return False
    obs = data["observation"]
    return (event_scope(obs, binding, private)
            and live(j, dict(segment=obs["segment"], source=ident)))


def step(store,ref,kind):
    m=store.ref(ref)
    require(m["kind"]==kind and m["branch"]==store.control.root,"exchange_origin")
    return store.adapter.original(store.db,ref)


def confirmed_delivery(store,x,private,*,reply_to=None,address=None):
    """Resolve the exact native message and its matching delivery in a committed view."""
    require(x["state"]==("sent" if private else "simulated"),"exchange_scope")
    msg=step(store,x["out"],"message")
    notice=step(store,x["notice"],"delivery")
    require(msg["source"]=="chat" and msg["from"]=="pisces" and
            msg.get("reply_to")==reply_to and (not address or msg["to"]==address) and
            hashed(msg["content"])==x.get("body_hash",x.get("digest")) and
            notice["trigger_step"]==x["out"] and notice["to"]==msg["to"] and
            notice["source"]=="slack-bridge" and notice["transport"]=="slack" and
            notice["status"]==("delivered" if private else "skipped"),"exchange_proof")
    return msg


def product(r,x,private,*,reply_to=None,address=None):
    state=x["state"]
    item=dict(state=state,index=x.get("index",1),purpose=x.get("purpose","reply"))
    if state=="dropped" and x.get("reason")=="grouped":
        item["reason"]="grouped"
    if state not in ACK:
        return item
    msg=confirmed_delivery(r.store,x,private,reply_to=reply_to,address=address)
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
        if (not grant.native_history and old and old.data["refs"]==refs
                and old.data["segment"]!=inv.segment):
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
            if not grant.native_history and len(pending)==3:
                break
    if not pending:
        return []
    return material(j,grant,pending)


def material(j,grant,pending):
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
            if first and "received_version" in first.data:
                # This is an observation without any reply product. An
                # optional later share has its own independent proof.
                obs = first.data["observation"]
                step_id = obs["refs"][-1]
                message = step(r.store, step_id, "message")
                require(not tail and message["source"]=="chat" and message["to"]=="pisces"
                        and hashed(message["from"])==obs["pair_digest"]
                        and message["content"]==obs["content"]
                        and value(r.db, "SELECT 1 FROM messages WHERE step=? AND account=?",
                                  (step_id, experience.account_id(network, message["from"]))),
                        "feedback_account")
                entry.update(source=ident, incoming=step_id, received=message["content"],
                             kind="received_event", received_version=first.data["received_version"],
                             evidence=paired_evidence())
                items.append((entry,refs,domains))
                continue
            if first:
                x=first.data
                incoming=step(r.store,x["incoming"],"message")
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


def recall(j,grant,binding,data=None):
    """Read a small, verified exchange history, independent of the live reply lease.

    Only terminal direct exchanges belonging to the same operator-bound
    pseudonym are eligible. Replacement and erasure invalidate old records.
    A grouped question stays readable in unified mode without a reply right.
    """
    from .journal import digest
    require(grant.id==j.grant and grant.paired_dm and j.control.identity.name=="pisces"
            and j.control.cfg["identity_scope"]=="single_user" and binding,"history_scope")
    digest(binding)
    from .recall import cursor,page,finish
    data={} if data is None else data
    before,offset,limit,size=cursor(data,grant,3)
    private=grant.purpose=="private"
    terminal={"sent" if private else "simulated","skipped","no_reply","failed","unknown","dropped"}
    with j._mutex:
        items=list(j.items("reply").items())
        if grant.event_dm:
            items.extend((ident, row) for ident,row in j.items("inbox").items()
                         if received(j,ident,row,binding,private))
        tails={}
        for obj in j.items("part").values():
            p=obj.data
            if p["purpose"] in ("reply","answer"):
                tails.setdefault(p["group"],[]).append(obj)
        answers={}
        for obj in j.items("followup").values():
            answers[obj.data["reply"]]=key("followup",obj.data["thread"])
        selected=[]
        for ident,record in sorted(items,key=lambda it:j.events[it[1].ref]["seq"],reverse=True):
            x=record.data
            if "received_version" in x:
                if j.events[record.ref]["seq"] < before:
                    selected.append((ident, record, [], [record.ref]))
                    if len(selected)>limit:
                        break
                continue
            if x.get("grouped_into") and not (grant.scheduling.unified_agency and
                    x["state"]=="dropped" and x.get("reason")=="grouped"):
                continue
            if (j.events[record.ref]["seq"]>=before or x["state"] not in terminal or not live(j,x) or
                    x["ticket"]["real"]!=private or hashed(x["ticket"]["address"])!=binding):
                continue
            extra=[]
            for k in (key("outbound",x["grant"],x.get("unit"),"reply"),answers.get(ident)):
                extra.extend(sorted((p for p in tails.get(k,[]) if p.data["state"] in terminal
                                     and p.data["grant"]==x["grant"]),key=lambda r:r.data["index"]))
            selected.append((ident,record,extra,[r.ref for r in (record,*extra)]))
            if len(selected)>limit:
                break
    history=dict(scope="Paired history, newest first. Only sent confirms delivery. "
                       "simulated=offline, skipped=not sent, unknown=unconfirmed. No send authority.",exchanges=[])
    if grant.event_dm:
        history["scope"] += " A received_event creates no reply task. Shares are separate. " + PAIRED_EVIDENCE_SCOPE
    refs=[]
    last=None
    for entry,sources,domains in material(j,grant,selected[:limit]):
        seq=j.events[sources[0]]["seq"]
        require(not offset or seq+1==before,"history_cursor")
        if not page(history,refs,"exchanges",entry,sources,seq,offset,size,data.get("record_hash")):
            if "next" not in history:
                history["next"]=dict(before=last)
            break
        last=seq
    if len(selected)>limit and "next" not in history:
        history["next"]=dict(before=last)
    if "next" in history:
        history["older_omitted"]=True
    return finish(history,data,offset),refs


def recent_checks(j, grant, inv, binding, backend, version, *, workset_change=None):
    """Keep the disposition of a verified history lookup across working threads.

    Only the same active pair and incoming revision qualify. Reading older
    pages or attempting a command does not establish a check of the head.
    """
    from .activity import recent_actions

    if not (grant.paired_dm and binding and inv.role == "monolith"
            and j.control.identity.name == "pisces"
            and j.control.cfg["identity_scope"] == "single_user"
            and grant.id == j.grant and not j.get("followup", inv.thread)):
        return None
    domain = {"private", "slack"} if grant.purpose == "private" else {"synthetic"}
    allowed = set(backend.domains)
    if not domain <= allowed:
        return None
    with j._mutex:
        refs = []
        latest = None
        for row in recent_actions(j, grant):
            x = row.data
            check = x.get("conversation_check")
            if not check:
                continue
            if (not isinstance(check, dict) or type(check.get("version")) is not type(version)
                    or check.get("version") != version or latest and check != latest
                    or not all(type(check.get(k)) is str and check[k] for k in ("reply", "receipt"))):
                break
            event = j.events[row.ref]
            if not (event["kind"] == "action.terminal" and x.get("state") == "finished"
                    and x.get("rc") == 0 and not x.get("refusals") and x.get("result")
                    and check["receipt"] in event.get("refs", ()) and set(row.domains) <= allowed):
                continue
            if latest is None:
                inbox_entry = check.get("event") is True and grant.event_dm
                reply = j.get("inbox" if inbox_entry else "reply", check["reply"])
                if not reply or reply.ref != check["receipt"] or not set(reply.domains) <= allowed:
                    return None
                r = reply.data
                if inbox_entry:
                    if not received(j, check["reply"], reply, binding, grant.purpose=="private"):
                        return None
                elif not (live(j, r) and not r.get("grouped_into")
                        and r["ticket"]["real"] == (grant.purpose == "private")
                        and hashed(r["ticket"]["address"]) == binding
                        and r["state"] in (*ACK, "no_reply", "skipped", "dropped", "failed", "unknown")):
                    return None
                latest = check
                unit = j.get("unit", x["request"])
                if not unit or not unit.data.get("segment"):
                    return None
                current = unit.data["segment"] == inv.segment
                status = "not_requested" if inbox_entry else r["state"]
                domain.update(reply.domains)
                refs.append(reply.ref)
            domain.update(row.domains)
            refs.append(row.ref)
        if latest:
            # A history read can return an older terminal exchange while a
            # newer one is queued. Keep its revision separate from the
            # revision at which the lookup succeeded.
            reply_version = r.get("version")
            data = dict(
                checks=len(refs)-1, direct_reply=status,
                checked_at_version=version, direct_reply_version=reply_version,
                last_check="this_wake" if current else "earlier_wake",
                scope="Checks of the latest terminal direct exchange at this inbox revision. "
                      "History gives no pending task. Only sent confirms delivery. "
                      "See paired_feedback for separate shares.",
            )
            if inbox_entry:
                data["received_version"] = r["received_version"]
                data["scope"] = ("History check of an incoming event. No reply was assigned. "
                                 "Any separate share has its own delivery receipt.")
            if (workset_change and type(version) is int and type(reply_version) is int
                    and workset_change["current"] == version == reply_version):
                data["workset_change"] = "checked_at_current_version"
                data["scope"] += (" The paired.conversation change predates the latest check. "
                                  "This delta alone gives no evidence of a newer message.")
            return data, refs, sorted(domain)
    return None


def presentations(j,e,m):
    for item in m["included"]:
        if item["kind"]=="paired_feedback" and item["complete"]:
            k="feedback."+item["id"]
            old=j.get("access",k)
            if not old or old.data["refs"]!=item["refs"]:
                yield change("access",k,old,dict(request=e["request"],segment=e["segment"],
                    refs=item["refs"],hash=item["hash"],state="presented",at=j.clock()))
