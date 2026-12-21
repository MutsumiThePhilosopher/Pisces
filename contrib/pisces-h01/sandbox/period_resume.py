"""Same-budget successor after one lost Terra completion. No provider or delivery calls.

Only the new owner, in a restored stage, may record a permanent hold. The old
seal, original unknown receipt and missing usage remain immutable.
"""

import os

from pisces_h01.codec import hashed, require, uid
from pisces_h01.config import private
from pisces_h01.continuity.journal import change, digest, integer
from pisces_h01.continuity.ledger import idle_recap, lost_terra, quarantined, recap_timeout
from pisces_h01.continuity.policy import MIXED, OWL, TERRA_HOLD, UNLIMITED, Grant, PublicGrant

from . import period_sharing as sharing

SCHEMA = "pisces.paired.until/16"
ALLOW = "same-budget-after-isolated-terra-loss"
RECAP = "same-budget-public-after-unconfirmed-recap"
PROOF = "pisces.terra-hold/1"
PHASE = "reconciliation_required"
GENERATION = 68
PARENT = "cea03f7441c8c1d20cd5b778134d049664f626f64cb66860078c916fcf3a53fe"
ANCHOR = "2b8fcda79ce5c74677d2eaa3b4dd62addbb2c91b6c9972d179a38001205da66b"
OUTER = "bb9902d800176a0fd0fcd67fcd80fc773b84938d6e1dec124bfc23431d787ac2"
FIRST_TICKET = "9231f6f252af5d73f9714acd256809bdf69c36f12b17ae1cf1ab540e0353e698"
FIRST_MAIL = "4b80f2fa2d62d67398760a510fda01aac250fffa071992366772c3619c70976c"
EARLIEST = 1797839691
UNTIL = sharing.UNTIL
INBOX = sharing.INBOX
inbox_start = sharing.inbox_start
PENDING = {"unit": 1, "unmetered": 1, "action": 0, "migration": 0, "part": 0, "reply": 0}


def explicit(obj):
    return (
        obj.get("schema") == SCHEMA
        and (obj.get("allow") == ALLOW or obj.get("allow") == RECAP
             and obj.get("reading") is not None and obj.get("owl") == OWL)
        and type(obj.get("generation")) is int
        and obj["generation"] >= GENERATION
        and obj.get("initiatives") == UNLIMITED
        and "reviewed" in obj
        and "refresh" not in obj
        and "agency" not in obj
    )


def window(obj, started):
    return explicit(obj) and type(started) is int and EARLIEST <= started < obj["until"] == UNTIL


def public_hold(obj):
    return explicit(obj) and obj["allow"] == RECAP


def matches(obj, proof):
    return (explicit(obj) and type(proof) is dict and proof.get("schema") == PROOF
            and (proof.get("recap") is True if public_hold(obj) else "recap" not in proof))


def inherited(obj, parent, started):
    from .period_epoch import FIXED
    from . import period_cadence as cadence

    initial = obj["generation"] == GENERATION
    if public_hold(obj):
        # The only submission in that block was the lost auxiliary request.
        if not (cadence.explicit(parent) and parent["allow"] == cadence.READ
                and obj["generation"] > GENERATION and parent["until"] == UNTIL):
            return False
    return (
        window(obj, started)
        and (sharing.explicit(parent) and hashed(parent) == PARENT if initial else
             explicit(parent) or cadence.explicit(parent))
        and obj["predecessor_span"] == parent["id"] != obj["id"]
        and parent["generation"] < obj["generation"]
        and obj.get("owl") == parent.get("owl") == OWL
        and obj.get("reading") == parent.get("reading")
        and obj["terra_spent"] >= parent["terra_spent"] + TERRA_HOLD
        and obj["paid_micro_cny"] >= parent["paid_micro_cny"]
        and all(obj[k] == parent[k] for k in (*FIXED, "funding", "context", "study", "pair", "until"))
    )


def parent_matches(generation, state, grant, authority, receipt):
    return (
        generation > GENERATION
        or generation == GENERATION
        and authority == PARENT
        and hashed([generation, state, grant, 25, receipt]) == ANCHOR
    )


def evidence(generation, state, grant, epoch, request, receipt, confirmed, sent, *, recap=False):
    proof = {
        "schema": PROOF,
        "grant": uid(grant),
        "epoch": integer(epoch, 1),
        "request": uid(request),
        "state": digest(state),
        "receipt": digest(receipt),
        "hold": TERRA_HOLD,
        "sent": integer(sent),
        "evidence": hashed([generation, state, grant, epoch, request, receipt, digest(confirmed), sent]),
    }
    if recap:
        require(not sent and confirmed == hashed({}) and generation > GENERATION, "recap_evidence")
        proof["recap"] = True
    return proof


def finding(view, report):
    """Read-only verification on the isolated copy. A count alone never identifies the unit."""
    from .continuity_vault import unsettled

    if (
        report.get("generation", 0) < GENERATION
        or report["ready"]
        or report.get("pending") != PENDING
        or not view.grant
    ):
        return None
    pending = unsettled(view)
    units = [x.data for x in view.items("unit").values() if x.data["grant"] == view.grant]
    if not units or [hashed(u["receipt"]) for u in units] != report["proofs"]:
        return None
    u = units[-1]
    r, req = u["receipt"], u["request"]
    recap = idle_recap(u)
    if recap and (len(units) != 1 or report["generation"] <= GENERATION
                  or any(x.data.get("grant") == view.grant
                         for kind in ("action", "reply", "part")
                         for x in view.items(kind).values())):
        return None
    if not (
        (recap or lost_terra(r) and u["role"] == "monolith")
        and pending["unit"] == pending["unmetered"] == [req]
        and u["epoch"] == view.epoch == report["epoch"]
        and u["state"] == u["accounting"] == "unknown"
        and u["provider"] == "codex"
        and u.get("wire_hash")
        and u.get("presented")
        and u.get("cancel_at")
        and u.get("ended_at")
        and u["reserved_at"] <= u["presented"] <= u["cancel_at"] <= u["ended_at"]
        and all(r[k] == u[k] for k in ("grant", "epoch", "request", "generation", "model", "provider"))
        and not any(
            x.data.get("request") == req or x.data.get("pending") or x.data.get("partial")
            for x in view.items("action").values()
            if x.data.get("grant") == view.grant
        )
        and all(
            x.data["state"] == "closed"
            for x in view.items("service").values()
            if x.data.get("owner") == view.epoch
        )
    ):
        return None
    posts = {
        x.data["id"]: x.data["state"]
        for k in ("reply", "part")
        for x in view.items(k).values()
        if x.data.get("grant") == view.grant and x.data["state"] == "sent"
    }
    if hashed(posts) != report["confirmed_hash"] or not parent_matches(
        report["generation"], report["continuity_digest"], view.grant, PARENT, hashed(r)
    ):
        return None
    return evidence(
        report["generation"],
        report["continuity_digest"],
        view.grant,
        view.epoch,
        req,
        hashed(r),
        hashed(posts),
        len(posts),
        recap=recap,
    )


def eligible(report, obj):
    """Do not change the global preflight result or unlock any other kind of launch."""
    p = report.get("terminal_review")
    return (
        matches(obj, p)
        and report["ready"] is False
        and report["pending"] == PENDING
        and report.get("pending_periods") == 0
        and report.get("old_incomplete") is False
        and report["generation"] == obj["generation"]
        and report["last_grant"] == p["grant"]
        and p["epoch"] == report["epoch"]
        and p["state"] == report["continuity_digest"]
        and p["hold"] == TERRA_HOLD
        and obj["reviewed"] == hashed(p)
        and not any(report.get(k) for k in ("crossed_review", "fault_review", "queue_review"))
    )


def verify(path, info, frame, seal, proof):
    """Independently bind the sealed mirror and all delivery acknowledgements."""
    from . import period_cadence as cadence
    from . import managed_period as owner
    from . import period_service, period_status

    carry = info["carry"]
    folder = private(path.parent / ("span-" + uid(carry["span"])), True)
    auth, end = owner.read(folder / "authority"), owner.read(folder / "closed")
    parent = auth["terms"]
    g = Grant.load(info["authority"])
    gen = seal["generation"]
    s, m = frame["summary"], frame["mail"]
    rows = list(period_status.usage_rows(path, g))
    n = len(rows)
    require(n == len(frame["proof"]) == frame["report"]["used"] == seal["reserved"] > 0, "hold_count")
    ticket = owner.read(path / f"reservation-{n:03}")
    rec = owner.read(path / f"receipt-{n:03}")
    attempts = sorted((owner.read(x) for x in path.glob("mail-attempt-*")), key=lambda x: x["key"])
    if gen == GENERATION:
        require(
            hashed([info, frame, seal, auth, end]) == OUTER
            and hashed(ticket) == FIRST_TICKET
            and hashed(attempts) == FIRST_MAIL
            and n == 103
            and s["epoch"] == 25,
            "hold_anchor",
        )
    require(
        gen == info["previous"] + 1 == parent["generation"] + carry["block"]
        and auth["stamp"] == carry["authority"] == hashed(parent)
        and parent["id"] == carry["span"]
        and parent["until"] == end["until"] == carry["until"] == UNTIL
        and (sharing.explicit(parent) if gen == GENERATION else
             explicit(parent) or (cadence.explicit(parent) and g.rest_ms == 0))
        and parent_matches(gen, seal["digest"], g.id, auth["stamp"], hashed(rec))
        and g.id == s["grant"] == frame["grant"]
        and g.managed_image
        and g.paired_dm
        and g.purpose == "private"
        and g.policy_version == MIXED
        and g.initiative_limit == UNLIMITED
        and not period_service.held(path / "grant")
        and end["blocks"] == carry["block"]
        and seal["ok"] is end["ok"] is False
        and seal["stopped"] is end["stopped"] is True
        and not seal["automatic_resume"]
        and not end["automatic_resume"]
        and seal["replay_matches"]
        and not seal.get("recovered")
        and "recovery" not in frame
        and seal["reason"] == end["reason"] == s["phase"] == PHASE
        and seal["epoch"] == s["epoch"] == frame["epoch"]
        and seal["digest"] == frame["digest"]
        and seal["pending"] == PENDING
        and frame["report"]["pending"] == [ticket["request"]]
        and not seal["failures"]
        and s["started"] == s["ended"] > 0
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
        and not any(
            os.path.lexists(d / k)
            for d in (path, folder)
            for k in ("stage", "owner-revoked", "returned", "halt", "drain")
        ),
        "hold_closed",
    )
    recap = proof.get("recap") is True
    if recap:
        require(
            type(g) is PublicGrant and g.rest_ms == 0 and g.web_reads == UNLIMITED
            and cadence.explicit(parent) and parent["allow"] == cadence.READ
            and carry.get("reading") == parent.get("reading") and parent.get("reading")
            and n == 1 and s["started"] == 1 and not attempts and not m["sent"]
            and not s.get("web") and ticket["role"] == "recap"
            and ticket["effort"] == "high" and ticket["receive"] == 2048
            and ticket["inactivity_ms"] == 63000 and ticket["policy"] == g.fingerprint
            and recap_timeout(rec),
            "hold_recap",
        )
    else:
        require(lost_terra(rec) and ticket["role"] == "monolith"
                and ticket["inactivity_ms"] == 300000, "hold_binding")
    require(
        frame["proof"][-1] == hashed(rec)
        and ticket["request"] == rows[-1]["id"] == rec["request"]
        and not rows[-1]["resolved"]
        and all(x["resolved"] for x in rows[:-1])
        and proof
        == evidence(
            gen,
            seal["digest"],
            g.id,
            seal["epoch"],
            rec["request"],
            hashed(rec),
            frame["confirmed_hash"],
            m["sent"],
            recap=recap,
        ),
        "hold_binding",
    )
    mail, _ = period_status.messages(path, g, {})
    require(
        m == seal["mail"]
        and not m["fault"]
        and not m["unknown"]
        and m["attempts"] == mail["delivered"] == m["sent"] == len(attempts)
        and all(a["request"] != rec["request"] for a in attempts),
        "hold_delivery",
    )
    return True


def stage(view, report, grant):
    """Recompute on the restored HOME before the next owner can start a worker."""
    from .continuity_vault import unsettled
    from .period_controller import posts

    p = report.get("terminal_review")
    if not (p and p.get("schema") == PROOF):
        require(not any(unsettled(view).values()), "not_quiescent")
        return None
    current = dict(
        report,
        confirmed_hash=posts(view),
        proofs=[
            hashed(x.data["receipt"])
            for x in view.items("unit").values()
            if x.data["grant"] == view.grant
        ],
    )
    require(
        grant.purpose == "private"
        and grant.managed_image
        and grant.paired_dm
        and grant.policy_version == MIXED
        and grant.initiative_limit == UNLIMITED
        and grant.terra_spent >= TERRA_HOLD
        and (type(grant) is PublicGrant) == (p.get("recap") is True)
        and (not p.get("recap") or grant.terra_spent >= 2 * TERRA_HOLD)
        and grant.id != view.grant
        and report.get("isolate") == hashed(p)
        and p == finding(view, current),
        "hold_replay",
    )
    return p


def record(journal, proof):
    if proof is None:
        return
    row = journal.get("unit", proof["request"], required=True)
    data = dict(row.data, state="quarantined", quarantine=proof)
    require(
        row.data["state"] == "unknown"
        and row.data["grant"] != journal.grant
        and journal.epoch == proof["epoch"] + 1
        and quarantined(data),
        "hold_disposition",
    )
    journal.emit(
        "compute.quarantined",
        [change("unit", proof["request"], row, data)],
        [row.ref],
        {"proof": hashed(proof), "hold": TERRA_HOLD},
    )
