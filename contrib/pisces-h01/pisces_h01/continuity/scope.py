"""Live source checks, independent of recency, context width or provider caching."""
from __future__ import annotations

import hashlib

from .. import meter
from ..codec import canonical, fields, key, parse, require, uid

RETRACTIONS="source.withdrawals"
WITHDRAWAL_PREFIX="source.withdrawal."


def withdrawal_key(source, segment):
    return WITHDRAWAL_PREFIX + key("segment", source, segment)


def retires(observation):
    # An ordinary corrected hypothesis remains legitimate history. A Slack
    # replacement retires the old account utterance. A gap is not consent.
    return (observation.phase in ("deleted","gap") or
            observation.phase=="edited" and observation.source=="paired.dm")


def retirement_dependencies(observation):
    if not retires(observation):
        return ()
    return RETRACTIONS, withdrawal_key(observation.source, observation.segment)


def retired_steps(j):
    """Native IDs, not text matches. Distinct observations may be byte-identical."""
    from .feedback import live
    lost=set()
    groups=set()
    for ident, record in j.items("inbox").items():
        if "received_version" not in record.data:
            continue
        obs = record.data["observation"]
        if (obs["phase"] in ("final", "edited") and
                not live(j, dict(segment=obs["segment"], source=ident))):
            lost.add(obs["refs"][-1])
    replies=j.items("reply")
    for record in replies.values():
        row=record.data
        if not live(j,row):
            lost.add(row["incoming"])
            if row.get("out"):
                lost.add(row["out"])
            if row.get("unit"):
                groups.add(key("outbound",row["grant"],row["unit"],"reply"))
    for record in j.items("part").values():
        row=record.data
        answer=False
        if row["purpose"]=="answer":
            follow=j.get("followup",row["thread"])
            reply=follow and replies.get(follow.data["reply"])
            answer=not reply or not live(j,reply.data)
        if row.get("out") and (answer or row.get("group") in groups):
            lost.add(row["out"])
    return lost


NOTES="pisces.person_notes_input/1"


def note_basis(j,trigger,supplied,origin,unit):
    """Record the prior version in the signed input history before an update.

    This receipt covers only data supplied to the successful notes request.
    It is neither a new memory source nor a claim that a pending rename succeeded.
    """
    from .journal import change
    last=parse(supplied,meter.INPUT_FRAME)
    fields(last,("previous_notes","version"),("omitted",))
    prev=last["previous_notes"]
    require(last["version"]==(hashlib.sha256(prev.encode()).hexdigest() if prev else None),
            "notes_version")
    sources=unit["manifest"]["included"][0]["visible_steps"]
    require(trigger in sources and unit["role"]=="notes" and
            unit["state"]=="completed" and unit["epoch"]==j.epoch,"notes_origin")
    version=last["version"]
    if not prev:
        origin=None
    entry=dict(schema=NOTES,trigger=trigger,previous_notes=prev,previous_source=origin,
               sha256=version,sources=sources,request=unit["request"])
    ident=key(NOTES,trigger)
    before=j.get("unit",unit["request"],required=True)
    refs=[before.ref,*sources]
    if origin:
        ref=j.get("manifest",key(NOTES,origin))
        if ref:
            refs.append(ref.ref)
    return j.emit("input.used",[change("manifest",ident,None,entry)],refs,
                  dict(role="notes",trigger=trigger,prior_version=version),domains=before.domains)


def retired_notes(j,lost):
    if not lost:
        return set()
    stale=set(lost)
    # Signed manifest insertion order is causal. Do not discard a later
    # independent utterance when a prior notes version loses a source.
    for record in j.items("manifest").values():
        m=record.data
        if m.get("schema")==NOTES and (m["previous_source"] in stale or lost.intersection(m["sources"])):
            stale.add(m["trigger"])
    return stale


def dialogue(j,role,prompt,trigger):
    """Apply the same revocations as continuity conversation to native chat history.

    Source metadata arrives from the managed launcher. Exclude it from the
    model-visible schema and record the actual visible step IDs separately.
    """
    lost=retired_steps(j)
    stale=retired_notes(j,lost)
    shown=[]
    kept=[]
    excluded=[]
    src=prompt["messages"]
    require(trigger not in lost and src,"stale_dialogue")
    if role=="responder":
        require(len(src)>=2 and src[-1].get("step_id")==trigger,"dialogue_trigger")
        for i,msg in enumerate(src):
            fields(msg,("role","content"),("step_id","note_from"))
            sid=msg.get("step_id")
            if sid is not None and uid(sid) in lost:
                excluded.append(sid)
                continue
            if sid is None:
                require(i==len(src)-2,"dialogue_coordinate")
                if msg.get("note_from") in stale:
                    excluded.append(msg["note_from"])
                    kept.append(dict(role="user",content="Earlier notes reference a withdrawn message."))
                    continue
            else:
                shown.append(sid)
            kept.append(dict(role=msg["role"],content=msg["content"]))
    else:
        require(role=="notes","dialogue_role")
        for msg in src[:-1]:
            row=parse(msg["content"],meter.INPUT_FRAME)
            sid=uid(row["step_id"])
            if sid in lost or row.get("reply_to") in lost:
                excluded.append(sid)
                continue
            shown.append(sid)
            kept.append(msg)
        previous=src[-1]
        if previous.get("note_from") in stale:
            excluded.append(previous["note_from"])
            previous=dict(role="user",content=canonical(dict(previous_notes="",version=None,
                omitted="withdrawn source")))
        kept.append({k:previous[k] for k in ("role","content")})
    require(kept,"dialogue_missing")
    return dict(prompt,messages=kept),tuple(shown),tuple(sorted(set(excluded)))
