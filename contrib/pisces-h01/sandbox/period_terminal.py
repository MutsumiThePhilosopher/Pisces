"""Manual review of sealed shellm terminal conditions.

Never re-run the returned text, claim an old DM, or rewrite a failed seal.
New parser reports take the normal local proposal_rejected path instead.
"""
from __future__ import annotations

import os

from pisces_h01.codec import fields, hashed, require, uid
from pisces_h01.config import private
from pisces_h01.continuity.cognition_compute import known_unsent
from pisces_h01.continuity.journal import digest
from pisces_h01.continuity.policy import Grant, MIXED
from . import period_delivery as delivery
from . import period_revision as revision
from . import period_resume as resume
from . import period_read_resume as public_read
from . import period_timeout as timeout

PROOF = "pisces.closed-text/1"
ALLOW = "reviewed-closed-text-same-funds"
RESIZE = "reviewed-closed-text-50000-same-funds"
KEYS = ("schema","grant","state","epoch","request","receipt","evidence","sent")


def plain_stop(r):
    """Less space than two fences. No hidden tool, uncertain usage or retry."""
    p = r.get("protocol") or {}
    c = p.get("counts") or {}
    n = c.get("content")
    return (r.get("provider") == "deepseek" and r.get("state") == "completed"
            and r.get("harness_end") and r.get("remote_end") and r.get("calls") == 1
            and r.get("retries") == 0 and r.get("usage") and p.get("tail") == "stop"
            and c.get("calls") == c.get("tool") == 0 and type(n) is int and 0 < n < 6)


def finding(view, report):
    if not report["ready"] and report.get("pending") == public_read.PENDING:
        return public_read.finding(view, report)
    if not view.grant or not report["ready"] or not report["proofs"]:
        return None
    services = [x.data for x in view.items("service").values() if x.data["owner"] == view.epoch]
    failed = [s for s in services if s["reason"] == "failed"]
    if len(failed) != 1:
        return None
    s = failed[0]
    deadline = s.get("code") == 1 and report.get("generation") == timeout.GENERATION
    posted = s.get("code") == 1 and report.get("generation") == delivery.GENERATION
    revised = s.get("code") == 1 and report.get("generation") == revision.GENERATION
    if (s["role"] != "monolith" or not (deadline or posted or revised or s.get("code") == 78 and not s["errors"]) or not s["units"]
            or any(x["state"] != "closed" or x["reason"] not in
                   ("failed","local_final","stale","yield","output_limit","proposal_rejected")
                   for x in services)):
        return None

    def owned(kind):
        return [x.data for x in view.items(kind).values() if x.data.get("grant") == view.grant]

    units = owned("unit")
    if not units:
        return None
    u = units[-1]
    acts = owned("action")
    replies = owned("reply") + owned("part") + owned("followup")
    if not (s["units"][-1] == u["request"] and u["role"] == "monolith" and u["mode"] == "tools"
            and u["segment"] == s["segment"] and u["epoch"] == view.epoch
            and [hashed(x["receipt"]) for x in units] == report["proofs"]
            and sorted(x["request"] for x in units) == sorted(k for x in services for k in x["units"])
            and sorted(x.get("id","") for x in acts) == sorted(k for x in services for k in x["jobs"])):
        return None
    if revised:
        jobs = owned("reply")
        if owned("followup") or not revision.review(services, units, acts, owned("part"), jobs, report["proofs"]):
            return None
        return dict(schema=revision.PROOF, grant=uid(view.grant), state=digest(report["continuity_digest"]),
                    epoch=view.epoch, request=uid(u["request"]), receipt=hashed(u["receipt"]),
                    evidence=revision.EVIDENCE, sent=1, incoming=uid(jobs[0]["id"]), ticket=hashed(jobs[0]))
    if posted:
        if (len(services) != 1 or owned("reply") or owned("followup")
                or not delivery.review(s, units, acts, replies)):
            return None
        return dict(schema=delivery.PROOF, grant=uid(view.grant), state=digest(report["continuity_digest"]),
                    epoch=view.epoch, request=uid(u["request"]), receipt=hashed(u["receipt"]),
                    evidence=hashed([s,units,acts,replies,report["proofs"]]), sent=1)
    if deadline:
        action = timeout.review(s,u,acts,replies)
        if not action:
            return None
    elif not (plain_stop(u["receipt"]) and not any(x["request"] == u["request"] for x in acts)
            and all(x["result"] and not x.get("partial") and not x.get("pending") and
                    (x["state"] == "finished" or x["state"] == "failed" and
                     x.get("reason") == "command_error") for x in acts)
            and all(x["state"] == "sent" for x in replies)):
        return None
    from pisces_h01.continuity.native import terminal_limit
    for x in units:
        r = x["receipt"]
        if not (known_unsent(x) or terminal_limit(x) or
                deadline and x is not u and x["state"] == "rejected" and timeout.earlier_empty(x,services,acts) or
                x["state"] == r["state"] == "completed" and x["accounting"] == "known"
                and x["presented"] and not x.get("cancel_at") and r.get("usage")
                and r["remote_end"] and r["harness_end"]):
            return None
    evidence = [s,u,action,report["proofs"]] if deadline else [s,u,report["proofs"]]
    return dict(schema=timeout.PROOF if deadline else PROOF, grant=uid(view.grant), state=digest(report["continuity_digest"]),
                epoch=view.epoch, request=uid(u["request"]), receipt=hashed(u["receipt"]),
                evidence=hashed(evidence), sent=len(owned("reply")))


def verify(path, info, frame, seal, proof):
    from . import managed_period as owner, period_epoch as epoch, period_service, period_status
    require(type(proof) is dict, "terminal_review_required")
    if proof.get("schema") == public_read.PROOF:
        return public_read.verify(path, info, frame, seal, proof)
    if proof.get("schema") == resume.PROOF:
        return resume.verify(path, info, frame, seal, proof)
    revised = proof.get("schema") == revision.PROOF
    fields(proof, KEYS + (("incoming", "ticket") if revised else ()))
    digest(proof["evidence"])
    g = Grant.load(info["authority"])
    carry = info["carry"]
    folder = private(path.parent/("span-"+uid(carry["span"])), True)
    auth = owner.read(folder/"authority")
    end = owner.read(folder/"closed")
    summary, m = frame["summary"], frame["mail"]
    require(proof["schema"] in (PROOF,timeout.PROOF,delivery.PROOF,revision.PROOF) and uid(proof["grant"]) == g.id == frame["grant"] == summary["grant"]
            and g.purpose == "private" and g.paired_dm and g.policy_version == MIXED and g.managed_image
            and proof["state"] == frame["digest"] == seal["digest"]
            and proof["epoch"] == frame["epoch"] == seal["epoch"] == summary["epoch"]
            and not period_service.held(path/"grant")
            and auth["terms"]["schema"] in epoch.SCHEMAS and auth["terms"]["id"] == carry["span"]
            and auth["stamp"] == carry["authority"] == hashed(auth["terms"])
            and seal["ok"] is end["ok"] is False and seal["stopped"] and end["stopped"]
            and not seal["automatic_resume"] and not end["automatic_resume"] and seal["replay_matches"]
            and not seal.get("recovered") and "recovery" not in frame
            and not any(seal["pending"].values()) and not frame["report"]["pending"]
            and summary["phase"] == seal["reason"] == end["reason"] == "segment_failed"
            and summary["failures"] == seal["failures"] == ["failed"]
            and summary["started"] == summary["ended"] > 0 and not summary["role"]
            and summary["unanswered"] == int(revised)
            and not any(summary[k] for k in ("mailbox","tools","queued","inflight","computing"))
            and m == seal["mail"] and not m["unknown"] and not m["fault"]
            and m["attempts"] == m["sent"] == proof["sent"] and end["blocks"] == carry["block"]
            and info["start"] <= end["ended"] < end["until"] == carry["until"]
            and not any(os.path.lexists(d/k) for d in (path,folder)
                        for k in ("stage","owner-revoked","returned","halt","drain"))
            and frame["proof"] and proof["receipt"] == frame["proof"][-1], "terminal_unsettled")
    rows = list(period_status.usage_rows(path,g))
    require(len(rows) == frame["report"]["used"] == len(frame["proof"])
            and rows[-1]["sample"]["role"] == "monolith" and rows[-1]["provider"] == "deepseek"
            and rows[-1]["id"] == uid(proof["request"]), "terminal_count")
    mail,_ = period_status.messages(path,g,{})
    posted = proof["schema"] == delivery.PROOF
    require(mail["delivered"] == (mail["share"] if posted or revised else mail["reply"]) == proof["sent"] and not any(mail[k] for k in
            ("failed","unconfirmed","skipped","simulated")), "terminal_delivery")
    from pisces_h01.continuity.providers.deep_wire import metered_limit
    for i, row in enumerate(rows,1):
        r = owner.read(path/f"receipt-{i:03}")
        if posted:
            require(timeout.tool_turn(r), "delivery_usage")
        require(row["resolved"] and r["request"] == row["id"] and hashed(r) == frame["proof"][i-1]
                and r["remote_end"] and r["harness_end"] and
                ((row["withdrawn"] and not r["usage"] and not r["activity_hash"] and r["calls"] == 0)
                 or not row["withdrawn"] and r["usage"] and r["retries"] == 0
                 and (r["state"] == "completed" or
                      proof["schema"] in (timeout.PROOF, revision.PROOF) and i < len(rows) and row["sample"]["role"] == "monolith"
                      and timeout.metered_empty(r,row["cap"]) and 0 <= row["charge"] <= row["held"] or
                      row["provider"] == "deepseek" and metered_limit(r,row["cap"]))), "terminal_meter")
    if revised:
        require(auth["terms"]["schema"] == delivery.SCHEMA and g.tool_seconds == 15, "revision_parent")
        return revision.verify(path,info,frame,seal,proof,rows,mail)
    if posted:
        require(auth["terms"]["schema"] == timeout.SCHEMA and g.tool_seconds == 15, "delivery_parent")
        return delivery.verify(path,info,frame,seal,proof,rows,mail)
    if proof["schema"] == timeout.PROOF:
        require(timeout.tool_turn(r) and not proof["sent"] and not m["received"]
                and frame["actions"] == seal["executions"] and seal["reserved"] == len(rows)
                and timeout.parent_matches(seal["generation"],seal["digest"],g.id,auth["stamp"],
                                           proof["receipt"]), "terminal_timeout")
    else:
        require(plain_stop(r), "terminal_stop")
    return True


def inbox_boundary(policy, terms, started, block):
    # A same-window continuation preserves the already reviewed poll boundary.
    if resume.review.for_terms(terms) in (resume.review.NOTES, resume.review.JOIN):
        return public_read.inbox_start(started, block)
    return policy.inbox_start(started, block)


def linked(path, info, frame, seal, child, auth):
    from . import managed_period as owner, period_epoch as epoch
    old, carry = info["carry"], child["carry"]
    current = auth["terms"]
    parent = owner.read(private(path.parent/("span-"+uid(old["span"])),True)/"authority")["terms"]
    proof = auth["terminal"]
    policy = finite(current)
    if policy:
        inherited = (policy.inherited(current,parent,auth["started"])
                     and carry["origin"] == old["origin"]
                     and carry["inbox_start"] == inbox_boundary(policy,current,auth["started"],child["start"]))
    else:
        inherited = (old["inbox_start"] == carry["inbox_start"] and
                     all(current[k] == parent[k] for k in ("funding","until","context","study","pair","owl")))
    require("crossing" not in auth and matches(current,proof) and inherited
            and (policy is not revision or carry.get("unanswered") == proof["incoming"])
            and current["reviewed"] == hashed(proof) and current["id"] == carry["span"]
            and auth["stamp"] == carry["authority"] == hashed(current)
            and current["previous"] == carry["previous"] == frame["grant"] and carry["block"] == 1
            and current["predecessor_span"] == parent["id"] == old["span"]
            and current["generation"] == seal["generation"] == child["previous"] == info["previous"]+1
            and child["previous_digest"] == seal["digest"]
            and current["prefix"] == seal["compatibility"]["prefix"]["sha256"]
            and all(child[k] == info[k] for k in ("root","instance","original_guard"))
            and current["guard"] == info["original_guard"]
            and epoch.same_scope(current,parent)
            and carry["owl"] == parent["owl"] and carry["until"] == current["until"]
            and carry.get("reading") == current.get("reading")
            and auth["started"] <= child["start"] < child["end"] <= current["until"]
            and verify(path,info,frame,seal,proof), "terminal_history")
    return True


def finite(obj):
    return {timeout.SCHEMA: timeout, delivery.SCHEMA: delivery, revision.SCHEMA: revision,
            resume.SCHEMA: resume, public_read.SCHEMA: public_read}.get(obj["schema"])


def allowed(obj):
    from . import period_epoch as epoch
    return ("reviewed" in obj and (obj["schema"], obj["allow"]) in
            ((epoch.CONTINUE, ALLOW),(epoch.RESIZE, RESIZE),(timeout.SCHEMA, timeout.ALLOW),
             (delivery.SCHEMA, delivery.ALLOW), (revision.SCHEMA, revision.ALLOW)))


def matches(obj, proof):
    policy = finite(obj)
    if policy in (resume, public_read):
        return policy.matches(obj, proof)
    return (allowed(obj) and type(proof) is dict and proof.get("schema") == (policy.PROOF if policy else PROOF))
