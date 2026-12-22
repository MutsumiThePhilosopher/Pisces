"""Resume a sealed, acknowledged public fetch once under the original window.

Neither the lost worker exit nor its output can be reconstructed. Resolve
only the outstanding read, with a pointer to its original observation. The
old action, seal, model receipts and correspondence remain immutable.
"""

import json
import os

from pisces_h01.adapter import Adapter, plain_file
from pisces_h01.codec import hashed, key, require, uid
from pisces_h01.config import private
from pisces_h01.continuity.journal import change
from pisces_h01.continuity.policy import (
    MIXED,
    OWL,
    TERRA_HOLD,
    UNLIMITED,
    Grant,
    PublicGrant,
)
from pisces_h01.continuity.restart_review import Review

SCHEMA = "pisces.paired.until/18"
ALLOW = "reviewed-public-read-same-window"
PHASE = "force"
PROOF = "pisces.receipted-read/1"
PENDING = {"unit": 0, "unmetered": 0, "action": 1, "migration": 0, "part": 0, "reply": 0}
UNTIL = 1797948000
INBOX = 1797905168
ORIGIN = {"bytes": 28339032, "sha256": "09274db00bced827ad12edc2fe6e4e2fc1a1e44d903e7051cad7508cdd6d7b54"}
PREFIX = {"bytes": 28670616, "sha256": "1533460459394bb2fdbd632c3e151521a427539f6af7980a2984627630749d32"}
APPROVED = Review(
    generation=75,
    epoch=33,
    closed=1797906521,
    authorized=1797909460,
    until=UNTIL,
    prior_holds=4,
    parent="0800ea10822a10a9352aadf243dba4f8daf43232344477cda37bd724bd7219a8",
    outer="7f16f51cb9bc4eaa5da02fc7bf805259967f5a04da0bb8ddf6fdb9a75ad1b697",
    anchor="458296de1d93bcf05099bacf1e7affed051404feaae6aa567fc5872cd3ac98f0",
    receipt="dbc668bc1018d84deac8b6b672e2dc23d105604c2f20ef7d54b30251dfab0412",
    proof="2635027f7c8ad0cf3f52e6dda2bb4cddd8564000712443daaa3c51533c33e8ec",
)
ACTION = "45159eb7d8f9cf6de9768100a61d7a09e269c81f43a859df0d4113ecee47ecc9"
PAID = 21_317_641
TERRA = 5_994_210


def parent_matches(generation, state, grant, authority, receipt):
    return (
        generation == APPROVED.generation
        and authority == APPROVED.parent
        and receipt == APPROVED.receipt
        and hashed([grant, state, receipt]) == APPROVED.anchor
    )


def for_proof(proof):
    if (
        type(proof) is dict
        and proof.get("schema") == PROOF
        and hashed(proof) == APPROVED.proof
        and proof.get("epoch") == APPROVED.epoch
        and proof.get("sent") == 0
        and parent_matches(
            APPROVED.generation, proof["state"], proof["grant"], APPROVED.parent, proof["receipt"]
        )
    ):
        return APPROVED
    return None


def identifier():
    return key("reviewed-restart", APPROVED.proof)


def explicit(obj):
    return (
        obj.get("schema") == SCHEMA
        and obj.get("allow") == ALLOW
        and obj.get("generation") == APPROVED.generation
        and obj.get("reviewed") == APPROVED.proof
        and obj.get("id") == identifier()
        and obj.get("until") == UNTIL
        and obj.get("prefix") == PREFIX["sha256"]
        and obj.get("owl") == OWL
        and obj.get("reading") is not None
        and obj.get("initiatives") == UNLIMITED
        and obj.get("terra_spent") == TERRA
        and obj.get("paid_micro_cny") == PAID
        and not {"refresh", "agency"}.intersection(obj)
    )


def window(obj, started):
    return explicit(obj) and type(started) is int and APPROVED.authorized <= started < UNTIL


def inbox_start(started, block):
    from .period_span import MAXIMUM

    require(APPROVED.authorized <= started <= block < UNTIL, "read_window")
    return max(INBOX, block + 10800 - MAXIMUM)


def inherited(obj, parent, started):
    from .period_epoch import FIXED
    from .period_resume import public_hold

    return (
        window(obj, started)
        and public_hold(parent)
        and hashed(parent) == APPROVED.parent
        and obj["predecessor_span"] == parent["id"] != obj["id"]
        and parent["generation"] + 1 == obj["generation"]
        and all(
            obj[k] == parent[k]
            for k in (*FIXED, "study", "funding", "pair", "owl", "reading", "context", "until")
        )
    )


def matches(obj, proof):
    return explicit(obj) and for_proof(proof) is not None and obj["previous"] == proof["grant"]


def eligible(report, obj):
    proof = report.get("terminal_review")
    return (
        matches(obj, proof)
        and report["ready"] is False
        and report["pending"] == PENDING
        and report["generation"] == APPROVED.generation
        and report["epoch"] == APPROVED.epoch
        and report["last_grant"] == proof["grant"]
        and report["continuity_digest"] == proof["state"]
        and report["prefix"] == PREFIX
        and report.get("pending_periods") == 0
        and report.get("old_incomplete") is False
        and not any(report.get(k) for k in ("crossed_review", "fault_review", "queue_review"))
    )


def terms(report, book, now):
    from .period_span import MINIMUM

    parent = book.prior
    require(
        book.end == PHASE
        and hashed(parent) == APPROVED.parent
        and book.isolated_tokens == APPROVED.prior_holds * TERRA_HOLD
        and APPROVED.authorized <= now <= UNTIL - MINIMUM,
        "read_authority",
    )
    # The original study was already charged on the first block of the parent.
    # Its validity is rechecked by the ordinary Span admission.
    obj = dict(
        parent,
        schema=SCHEMA,
        allow=ALLOW,
        id=identifier(),
        predecessor_span=parent["id"],
        previous=report["last_grant"],
        generation=report["generation"],
        prefix=report["prefix"]["sha256"],
        reviewed=APPROVED.proof,
    )
    obj.pop("refresh", None)
    obj.update(book.spent(parent).terms(unlimited=True))
    require(inherited(obj, parent, now) and eligible(report, obj), "read_scope")
    return obj


def _events(view, row):
    """Read only the pinned tail. The outer seal and the full replay bind both boundaries."""
    from .continuity_vault import anchor

    require(
        anchor(view.control, ORIGIN["bytes"]) == ORIGIN and anchor(view.control) == PREFIX, "read_prefix"
    )
    with plain_file(Adapter(view.control).path) as stream:
        stream.seek(ORIGIN["bytes"])
        tail = [json.loads(line) for line in stream]
    positions = {x["step_id"]: i for i, x in enumerate(tail)}
    closing = view.events[row.ref]
    opening = closing["refs"][0]
    event = view.events[opening]
    before = view.detail(opening)["changes"][0]["data"]
    require(
        closing["kind"] == "action.unknown"
        and event["kind"] == "action.running"
        and closing["grant"] == event["grant"] == view.grant
        and before["id"] == row.data["id"]
        and before["pending"] == row.data["pending"]
        and not any(x["type"] in ("delivery", "message") for x in tail),
        "read_origin",
    )
    web = [
        x for x in tail if x["type"] == "h01" and x.get("kind") in ("h01.web.requested", "h01.web.received")
    ]
    require(
        len(web) == 4
        and positions[opening]
        < positions[web[-2]["step_id"]]
        < positions[web[-1]["step_id"]]
        < positions[row.ref],
        "read_sequence",
    )
    return web


def _history(view, units, jobs, parts, events):
    services = [v.data for v in view.items("service").values() if v.data.get("owner") == view.epoch]
    if not (
        len(jobs) == len(units) == 15
        and len(services) == 2
        and len(parts) == 2
        and len({u["request"] for u in units}) == 15
        and all(s["state"] == "closed" and s["role"] == "monolith" for s in services)
        and sorted(u["request"] for u in units) == sorted(i for s in services for i in s["units"])
        and sorted(j["id"] for j in jobs) == sorted(i for s in services for i in s["jobs"])
        and [(p["request"], p["reason"]) for p in parts]
        == [(units[5]["request"], "tool_expired"), (units[8]["request"], "cooldown")]
        and all(
            p["purpose"] == "share"
            and p["index"] == 1
            and p["epoch"] == view.epoch
            and p["state"] == "skipped"
            and not p.get("out")
            and not p.get("notice")
            for p in parts
        )
    ):
        return False
    for i, (u, a) in enumerate(zip(units, jobs, strict=True), 1):
        r = u["receipt"]
        if not (
            a["epoch"] == u["epoch"] == view.epoch
            and a["request"] == u["request"] == r["request"]
            and a["role"] == u["role"] == "monolith"
            and u["provider"] == "deepseek"
            and u["mode"] == "tools"
            and u["accounting"] == "known"
            and u.get("presented")
            and not u.get("cancel_at")
            and r["grant"] == view.grant
            and r["state"] == u["state"] == "completed"
            and r["usage"]
            and r["remote_end"]
            and r["harness_end"]
            and r["calls"] == 1
            and r["retries"] == 0
            and a["attempts"] == 1
            and not any(a.get(k) for k in ("refusals", "partial", "published"))
            and [e["operation"] for e in a["effects"]]
            == {5: ["web"], 6: ["slack"], 9: ["slack"]}.get(i, [])
        ):
            return False
        if i < 15 and (
            a.get("pending")
            or not (
                a["state"] == "failed" and a.get("reason") == "BrokenPipeError"
                if i == 5
                else a["state"] == "finished" and a.get("result") is not None
            )
        ):
            return False
    a = jobs[-1]
    if not (
        a["state"] == "unknown"
        and a["reason"] == "unconfirmed_worker"
        and a["pending"]["operation"] == "web"
        and a.get("result") is None
        and a["rc"] is None
        and a.get("call")
        and a["id"] == key("proposal", a["request"], a["call"])
        and a["capability"] == "staged_local"
        and a["reconciliation"] == "effect_receipts_no_retry"
        and a["started"] <= a["pending"]["at"] <= a["ended"]
        and hashed(a) == ACTION
    ):
        return False
    if len(events) != 4 or jobs[4]["run"] == a["run"]:
        return False
    for i, (job, status) in enumerate(((jobs[4], "denied"), (a, "ok"))):
        request, response = events[2 * i : 2 * i + 2]
        if not (
            request["kind"] == "h01.web.requested"
            and response["kind"] == "h01.web.received"
            and request["payload"]["operation"] == "search"
            and request["payload"]["index"] == i
            and request["causal_refs"] == [events[0]["causal_refs"][0], job["run"]]
            and response["causal_refs"] == [request["step_id"]]
            and response["payload"]["status"] == status
        ):
            return False
    return True


def finding(view, report):
    from .continuity_vault import unsettled

    if (
        report.get("generation") != APPROVED.generation
        or report["ready"]
        or report.get("pending") != PENDING
        or report.get("prefix") != PREFIX
        or report.get("confirmed_hash") != hashed({})
        or not view.grant
        or view.epoch != report["epoch"]
        or view.epoch != APPROVED.epoch
        or not report.get("proofs")
        or not parent_matches(
            report["generation"],
            report["continuity_digest"],
            view.grant,
            APPROVED.parent,
            report["proofs"][-1],
        )
    ):
        return None

    def owned(kind):
        return [r.data for r in view.items(kind).values() if r.data.get("grant") == view.grant]

    units, jobs, parts = owned("unit"), owned("action"), owned("part")
    pending = unsettled(view)
    if (
        not jobs
        or owned("reply")
        or owned("followup")
        or pending.get("action") != [jobs[-1]["id"]]
        or any(t for k, t in pending.items() if k != "action")
        or [hashed(u["receipt"]) for u in units] != report["proofs"]
    ):
        return None
    row = view.get("action", jobs[-1]["id"], required=True)
    events = _events(view, row)
    if not _history(view, units, jobs, parts, events):
        return None
    result = {
        "schema": PROOF,
        "grant": view.grant,
        "epoch": view.epoch,
        "state": report["continuity_digest"],
        "request": row.data["request"],
        "receipt": report["proofs"][-1],
        "action": row.data["id"],
        "prior": row.ref,
        "requested": events[-2]["step_id"],
        "observed": events[-1]["step_id"],
        "evidence": hashed([row.data, events, parts]),
        "sent": 0,
    }
    return result if for_proof(result) else None


def parent_seal(seal):
    return (
        seal.get("generation") == APPROVED.generation
        and seal.get("epoch") == APPROVED.epoch
        and seal.get("reason") == PHASE
        and seal.get("pending") == PENDING
        and seal.get("ok") is False
        and seal["stopped"]
        and seal["replay_matches"]
        and not seal["automatic_resume"]
        and not seal.get("recovered")
    )


def verify(path, info, frame, seal, proof):
    """Second, independent check of the immutable operator receipts."""
    from . import managed_period as owner
    from . import period_resume, period_service, period_status

    carry = info["carry"]
    folder = private(path.parent / ("span-" + uid(carry["span"])), True)
    auth, end = owner.read(folder / "authority"), owner.read(folder / "closed")
    g = Grant.load(info["authority"])
    s, m = frame["summary"], frame["mail"]
    require(
        for_proof(proof)
        and parent_seal(seal)
        and hashed([info, frame, seal, auth, end]) == APPROVED.outer
        and auth["stamp"] == carry["authority"] == hashed(auth["terms"]) == APPROVED.parent
        and period_resume.public_hold(auth["terms"])
        and auth["started"] == carry["inbox_start"] == INBOX
        and carry["isolated_tokens"] == APPROVED.prior_holds * TERRA_HOLD
        and cover(g)
        and g.id == proof["grant"] == s["grant"] == frame["grant"]
        and seal["digest"] == proof["state"] == frame["digest"]
        and seal["epoch"] == s["epoch"] == frame["epoch"]
        and info["prefix"] == ORIGIN
        and seal["compatibility"]["prefix"] == PREFIX
        and auth["terms"]["until"] == end["until"] == carry["until"] == UNTIL
        and end["ended"] == APPROVED.closed
        and not end["ok"]
        and end["stopped"]
        and not end["automatic_resume"]
        and end["blocks"] == carry["block"] == 1
        and s["phase"] == end["reason"] == PHASE
        and s["started"] == s["ended"] == 2
        and not any(
            s[k]
            for k in (
                "role",
                "failures",
                "unanswered",
                "tools",
                "mailbox",
                "queued",
                "inflight",
                "computing",
            )
        )
        and not frame["report"]["pending"]
        and "recovery" not in frame
        and not seal["failures"]
        and not period_service.held(path / "grant")
        and not any(
            os.path.lexists(d / k)
            for d in (path, folder)
            for k in ("stage", "owner-revoked", "returned", "halt", "drain")
        ),
        "read_mirror",
    )
    require(
        m == seal["mail"]
        and not any(m[k] for k in ("attempts", "sent", "received", "fault", "unknown", "simulated"))
        and not any(path.glob("mail-attempt-*"))
        and not any(path.glob("mail-receipt-*")),
        "read_delivery",
    )
    rows = list(period_status.usage_rows(path, g))
    require(
        len(rows) == len(frame["proof"]) == seal["reserved"] == frame["report"]["used"] == 15
        and frame["actions"] == seal["executions"] == 13
        and frame["proof"][-1] == proof["receipt"]
        and proof["request"] == rows[-1]["id"]
        and all(
            r["resolved"]
            and not r["withdrawn"]
            and r["provider"] == "deepseek"
            and r["sample"]["role"] == "monolith"
            and 0 <= r["charge"] <= r["held"]
            for r in rows
        )
        and g.flash_paid_micro + sum(r["charge"] for r in rows) == PAID
        and g.terra_spent == TERRA,
        "read_usage",
    )
    return True


def cover(g):
    return (
        type(g) is PublicGrant
        and g.purpose == "private"
        and g.paired_dm
        and g.managed_image
        and g.policy_version == MIXED
        and g.rest_ms == 0
        and g.initiative_limit == g.web_reads == UNLIMITED
    )


def stage(view, report, grant):
    from .period_controller import posts

    proof = report["terminal_review"]
    require(
        for_proof(proof)
        and report.get("isolate") == APPROVED.proof
        and cover(grant)
        and grant.id == key("span-block", identifier(), 0, proof["state"])
        and grant.id != view.grant
        and grant.until_ms <= UNTIL * 1000
        and grant.terra_spent == TERRA
        and grant.flash_paid_micro == PAID,
        "read_grant",
    )
    current = dict(
        report,
        confirmed_hash=posts(view),
        proofs=[
            hashed(x.data["receipt"]) for x in view.items("unit").values() if x.data["grant"] == view.grant
        ],
    )
    require(finding(view, current) == proof, "read_replay")
    return proof


def record(journal, proof):
    """Only the new owner may append the disposition. No synthetic exit or tool result."""
    require(
        for_proof(proof)
        and journal.epoch == proof["epoch"] + 1
        and journal.grant == key("span-block", identifier(), 0, proof["state"]),
        "read_owner",
    )
    row = journal.get("action", proof["action"], required=True)
    a = row.data
    require(
        row.ref == proof["prior"]
        and hashed(a) == ACTION
        and a["state"] == "unknown"
        and a["grant"] == proof["grant"]
        and a["request"] == proof["request"]
        and a["pending"]["operation"] == "web"
        and not a["effects"],
        "read_action",
    )
    observation = dict(
        a["pending"],
        requested=proof["requested"],
        observed=proof["observed"],
        disposition="recorded_without_worker_result",
    )
    data = dict(
        a,
        state="cancelled",
        pending=None,
        effects=[observation],
        review=hashed(proof),
        reason="read_receipt_no_retry",
        prior_reason=a["reason"],
    )
    journal.emit(
        "action.reconciled",
        [change("action", a["id"], row, data)],
        [row.ref, proof["requested"], proof["observed"]],
        {"proof": hashed(proof), "worker_result": False, "replayed": False},
    )
