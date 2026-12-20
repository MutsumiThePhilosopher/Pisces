"""Manual continuation after an old shellm rejected an unexecutable text turn.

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
    if not view.grant or not report["ready"] or not report["proofs"]:
        return None
    services = [x.data for x in view.items("service").values() if x.data["owner"] == view.epoch]
    failed = [s for s in services if s["reason"] == "failed"]
    if len(failed) != 1:
        return None
    s = failed[0]
    if (s["role"] != "monolith" or s.get("code") != 78 or s["errors"] or not s["units"]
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
            and plain_stop(u["receipt"]) and not any(x["request"] == u["request"] for x in acts)
            and [hashed(x["receipt"]) for x in units] == report["proofs"]
            and sorted(x["request"] for x in units) == sorted(k for x in services for k in x["units"])
            and sorted(x["id"] for x in acts) == sorted(k for x in services for k in x["jobs"])
            and all(x["result"] and not x.get("partial") and not x.get("pending") and
                    (x["state"] == "finished" or x["state"] == "failed" and
                     x.get("reason") == "command_error") for x in acts)
            and all(x["state"] == "sent" for x in replies)):
        return None
    from pisces_h01.continuity.native import terminal_limit
    for x in units:
        r = x["receipt"]
        if not (known_unsent(x) or terminal_limit(x) or
                x["state"] == r["state"] == "completed" and x["accounting"] == "known"
                and x["presented"] and not x.get("cancel_at") and r.get("usage")
                and r["remote_end"] and r["harness_end"]):
            return None
    return dict(schema=PROOF, grant=uid(view.grant), state=digest(report["continuity_digest"]),
                epoch=view.epoch, request=uid(u["request"]), receipt=hashed(u["receipt"]),
                evidence=hashed([s,u,report["proofs"]]), sent=len(owned("reply")))


def verify(path, info, frame, seal, proof):
    from . import managed_period as owner, period_epoch as epoch, period_service, period_status
    require(type(proof) is dict, "terminal_review_required")
    fields(proof, KEYS)
    digest(proof["evidence"])
    g = Grant.load(info["authority"])
    carry = info["carry"]
    folder = private(path.parent/("span-"+uid(carry["span"])), True)
    auth = owner.read(folder/"authority")
    end = owner.read(folder/"closed")
    summary, m = frame["summary"], frame["mail"]
    require(proof["schema"] == PROOF and uid(proof["grant"]) == g.id == frame["grant"] == summary["grant"]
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
            and not any(summary[k] for k in ("unanswered","mailbox","tools","queued","inflight","computing"))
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
    require(mail["delivered"] == mail["reply"] == proof["sent"] and not any(mail[k] for k in
            ("failed","unconfirmed","skipped","simulated")), "terminal_delivery")
    from pisces_h01.continuity.providers.deep_wire import metered_limit
    for i, row in enumerate(rows,1):
        r = owner.read(path/f"receipt-{i:03}")
        require(row["resolved"] and r["request"] == row["id"] and hashed(r) == frame["proof"][i-1]
                and r["remote_end"] and r["harness_end"] and
                ((row["withdrawn"] and not r["usage"] and not r["activity_hash"] and r["calls"] == 0)
                 or not row["withdrawn"] and r["usage"] and r["retries"] == 0
                 and (r["state"] == "completed" or
                      row["provider"] == "deepseek" and metered_limit(r,row["cap"]))), "terminal_meter")
    require(plain_stop(r), "terminal_stop")
    return True


def linked(path, info, frame, seal, child, auth):
    from . import managed_period as owner, period_epoch as epoch
    old, carry = info["carry"], child["carry"]
    current = auth["terms"]
    parent = owner.read(private(path.parent/("span-"+uid(old["span"])),True)/"authority")["terms"]
    proof = auth["terminal"]
    require("crossing" not in auth and allowed(current)
            and current["reviewed"] == hashed(proof) and current["id"] == carry["span"]
            and auth["stamp"] == carry["authority"] == hashed(current)
            and current["previous"] == carry["previous"] == frame["grant"] and carry["block"] == 1
            and current["predecessor_span"] == parent["id"] == old["span"]
            and current["generation"] == seal["generation"] == child["previous"] == info["previous"]+1
            and child["previous_digest"] == seal["digest"]
            and current["prefix"] == seal["compatibility"]["prefix"]["sha256"]
            and all(child[k] == info[k] for k in ("root","instance","original_guard"))
            and current["guard"] == info["original_guard"] and old["inbox_start"] == carry["inbox_start"]
            and epoch.same_scope(current,parent)
            and all(current[k] == parent[k] for k in ("funding","until","context","study","pair","owl"))
            and carry["owl"] == parent["owl"] and carry["until"] == current["until"]
            and carry.get("reading") == current.get("reading")
            and auth["started"] <= child["start"] < child["end"] <= current["until"]
            and verify(path,info,frame,seal,proof), "terminal_history")
    return True


def allowed(obj):
    from . import period_epoch as epoch
    return ("reviewed" in obj and (obj["schema"], obj["allow"]) in
            ((epoch.CONTINUE, ALLOW),(epoch.RESIZE, RESIZE)))
