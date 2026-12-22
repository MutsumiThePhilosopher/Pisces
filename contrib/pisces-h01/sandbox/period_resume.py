"""Same-budget successor after one lost Terra completion. No provider or delivery calls.

Only the new owner, in a restored stage, may record a permanent hold. The old
seal, original unknown receipt and missing usage remain immutable.
"""

import os

from pisces_h01.codec import hashed, key, require, uid
from pisces_h01.config import private
from pisces_h01.continuity.journal import change, digest, integer
from pisces_h01.continuity import restart_review as review
from pisces_h01.continuity.ledger import (
    RETRY_PROOF,
    idle_recap,
    interrupted_auxiliary,
    interrupted_recap,
    interrupted_response,
    response_notice,
    lost_terra,
    quarantined,
    recap_timeout,
    retry_notice,
)
from pisces_h01.continuity.policy import (
    MIXED,
    OWL,
    TERRA_HOLD,
    UNLIMITED,
    Grant,
    PublicGrant,
)

from . import period_sharing as sharing
from . import period_read_resume as public_read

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
RETRY_GENERATION = 73
RETRY_PARENT = "cd0fc6ec281428069b68ec6202ea74cc0354ebaf301eed98bc4379d5e3d11497"
RETRY_ANCHOR = "5f8d6e92df58fb8c10ef4b260b5411533ed289a64a6c7e21675a12e8072a6e27"
RETRY_OUTER = "05539d9774e2ca7a6cc0ec0c5b11a8ed15187f3360d01e277be473135085d6a9"
EARLIEST = 1797839691
UNTIL = sharing.UNTIL
INBOX = sharing.INBOX
PENDING = {"unit": 1, "unmetered": 1, "action": 0, "migration": 0, "part": 0, "reply": 0}
NOTES_PREFIX = "935c4a5f9a1b506877c8433a6ce2ddef8528d78db374b592c65278f4824dc603"
NOTES_TERRA = 7011093
NOTES_PAID = 22159202
JOIN_PREFIX = "df54a5dc527bc334105151b335022847914973559e2ee0ebcb8687a6fa0a6017"
JOIN_TERRA = 8011093
JOIN_PAID = 24561608


def explicit(obj):
    if obj.get("allow") == review.JOIN_ALLOW:
        a = review.JOIN
        return (review.for_terms(obj) is a and obj.get("schema") == SCHEMA
                and obj.get("id") == key("reviewed-restart", a.proof)
                and obj.get("until") == a.until and obj.get("prefix") == JOIN_PREFIX
                and obj.get("terra_spent") == JOIN_TERRA and obj.get("paid_micro_cny") == JOIN_PAID
                and obj.get("initiatives") == UNLIMITED and obj.get("reading") is not None
                and obj.get("owl") == OWL and "refresh" not in obj)
    if obj.get("allow") == review.NOTES_ALLOW:
        return (review.for_terms(obj) is review.NOTES and obj.get("schema") == SCHEMA
                and obj.get("id") == key("reviewed-restart", review.NOTES.proof)
                and obj.get("until") == review.NOTES.until and obj.get("prefix") == NOTES_PREFIX
                and obj.get("terra_spent") == NOTES_TERRA and obj.get("paid_micro_cny") == NOTES_PAID
                and obj.get("initiatives") == UNLIMITED and obj.get("reading") is not None
                and obj.get("owl") == OWL and not {"refresh", "agency"}.intersection(obj))
    if obj.get("allow") == review.ALLOW:
        return (review.for_terms(obj) is not None and obj.get("schema") == SCHEMA
                and obj.get("initiatives") == UNLIMITED and obj.get("reading") is not None
                and obj.get("owl") == OWL and "refresh" in obj and "agency" not in obj)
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
    approval = review.for_terms(obj)
    if approval:
        return (explicit(obj) and type(started) is int
                and approval.authorized <= started < obj["until"] == approval.until)
    return explicit(obj) and type(started) is int and EARLIEST <= started < obj["until"] == UNTIL


def inbox_start(started, block):
    # Expired windows never bring their Slack polling range into a fresh grant.
    if started < UNTIL:
        return sharing.inbox_start(started, block)
    from .period_span import MAXIMUM
    require(any(a.authorized <= started <= block < a.until for a in review.APPROVED),
            "response_inbox")
    return max(started, block + 10800 - MAXIMUM)


def public_hold(obj):
    return explicit(obj) and obj["allow"] in (RECAP, review.ALLOW, review.NOTES_ALLOW, review.JOIN_ALLOW)


def matches(obj, proof):
    if obj.get("allow") in (review.ALLOW, review.NOTES_ALLOW, review.JOIN_ALLOW):
        return explicit(obj) and review.for_proof(proof) == review.for_terms(obj)
    return (explicit(obj) and type(proof) is dict and proof.get("schema") == PROOF
            and "responder" not in proof and "notes" not in proof
            and (proof.get("recap") is True if public_hold(obj) else "recap" not in proof))


def reviewed_retry(obj, parent):
    return (public_hold(obj) and public_hold(parent)
            and obj["generation"] == RETRY_GENERATION
            and obj["reviewed"] == RETRY_PROOF
            and hashed(parent) == RETRY_PARENT)


def inherited(obj, parent, started):
    from . import period_cadence as cadence
    from .period_epoch import FIXED

    approval = review.for_terms(obj)
    if approval is review.NOTES or approval is review.JOIN:
        return (window(obj, started) and (public_read.explicit(parent) if approval is review.NOTES
                else explicit(parent) and review.for_terms(parent) is review.NOTES)
                and hashed(parent) == approval.parent
                and obj["predecessor_span"] == parent["id"] != obj["id"]
                and parent["generation"] + 1 == obj["generation"]
                and obj["terra_spent"] >= parent["terra_spent"] + TERRA_HOLD
                and obj["paid_micro_cny"] >= parent["paid_micro_cny"]
                and all(obj[k] == parent[k] for k in (*FIXED, "funding", "study", "context",
                                                        "pair", "owl", "reading", "until")))
    if approval:
        return (window(obj, started) and public_hold(parent)
                and obj["id"] == key("reviewed-restart", approval.proof)
                and hashed(parent) == approval.parent and parent["until"] <= started
                and obj["predecessor_span"] == parent["id"] != obj["id"]
                and parent["generation"] < obj["generation"]
                and obj["study"] != parent["study"] and obj.get("reading") == parent.get("reading")
                and obj["terra_spent"] >= parent["terra_spent"] + TERRA_HOLD
                and obj["paid_micro_cny"] >= parent["paid_micro_cny"]
                and all(obj[k] == parent[k] for k in (*FIXED, "funding", "context", "pair", "owl")))
    initial = obj["generation"] == GENERATION
    # The first idle-timeout disposition was a sole auxiliary request.
    initial_recap = (cadence.explicit(parent) and parent["allow"] == cadence.READ
                     and obj["generation"] > GENERATION and parent["until"] == UNTIL)
    if public_hold(obj) and not (initial_recap or reviewed_retry(obj, parent)):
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
    if generation == review.JOIN.generation:
        a = review.JOIN
        return (authority == a.parent and receipt == a.receipt
                and hashed([generation, state, grant, a.epoch, receipt]) == a.anchor)
    if generation == review.NOTES.generation:
        return (authority == review.NOTES.parent and receipt == review.NOTES.receipt
                and hashed([generation, state, grant, review.NOTES.epoch, receipt]) == review.NOTES.anchor)
    return (
        generation > GENERATION
        or generation == GENERATION
        and authority == PARENT
        and hashed([generation, state, grant, 25, receipt]) == ANCHOR
    )


def evidence(generation, state, grant, epoch, request, receipt, confirmed, sent, *,
             recap=False, responder=False, notes=False):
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
    if responder:
        require(not recap and not sent and confirmed == hashed({}), "response_evidence")
        proof["responder"] = True
    if notes:
        require(not recap and not responder and sent == 2 and confirmed != hashed({}), "notes_evidence")
        proof["notes"] = True
    return proof


def retry_history(view, units, report):
    """Only the pinned block with five completed actions and one withdrawal."""
    if (report["generation"] != RETRY_GENERATION or len(units) != 7
            or not interrupted_recap(units[-1]) or view.epoch != 31):
        return False
    good, withdrawn = units[:5], units[5]
    ids = {u["request"] for u in good}
    actions = [x.data for x in view.items("action").values() if x.data.get("grant") == view.grant]
    return (
        len(ids) == 5 and len(actions) == 5
        and all(u["role"] == "monolith" and u["provider"] == "deepseek" for u in units[:6])
        and all(u["state"] == "completed" and u["accounting"] == "known"
                and u["receipt"].get("calls") == 1 for u in good)
        and withdrawn["state"] == "rejected" and withdrawn["accounting"] == "withdrawn"
        and withdrawn.get("presented") is None
        and withdrawn["receipt"].get("reason") == "changed_before_send"
        and withdrawn["receipt"].get("calls") == 0
        and all(a["state"] == "finished" and a.get("result") is not None
                and a.get("request") in ids and a.get("role") == "monolith"
                and not a.get("pending") and not a.get("partial") for a in actions)
        and not any(x.data.get("grant") == view.grant
                    for kind in ("reply", "part") for x in view.items(kind).values())
        and hashed([RETRY_GENERATION, report["continuity_digest"], view.grant,
                    view.epoch, hashed(units[-1]["receipt"])]) == RETRY_ANCHOR
    )


def joined_history(view, units):
    """The reviewed interruption followed two inbox observations and no send."""
    if len(units) != 54:
        return False
    def owned(kind):
        return [r.data for r in view.items(kind).values() if r.data.get("grant")==view.grant]
    jobs, replies = owned("action"), owned("reply")
    if len(jobs)!=49 or len(replies)!=2 or owned("part") or owned("followup"):
        return False
    dropped, failed = replies
    empty, withdrawn, last = units[46], units[52], units[53]
    metered = units[:52]
    completed = {u["request"] for u in metered if u["state"]=="completed"}
    return (
        len(completed)==51 and all(u["role"]=="monolith" and u["provider"]=="deepseek"
            and u["epoch"]==view.epoch for u in units[:-1])
        and all(u["accounting"]=="known" and u.get("presented") and u["receipt"].get("usage")
                and u["receipt"]["remote_end"] and u["receipt"]["harness_end"]
                and u["receipt"]["calls"]==1 for u in metered)
        and empty["state"]=="rejected" and empty["receipt"]["reason"]=="empty_response"
        and withdrawn["state"]=="rejected" and withdrawn["accounting"]=="withdrawn"
        and not withdrawn.get("presented") and withdrawn["receipt"].get("calls")==0
        and withdrawn["receipt"].get("reason")=="changed_before_send"
        and len({a["request"] for a in jobs})==49
        and all(a["request"] in completed and a["state"]=="finished" and a.get("rc")==0
                and a.get("result") and not a.get("refusals") and not a.get("partial")
                and not a.get("pending") for a in jobs)
        and dropped["state"]=="dropped" and dropped.get("reason")=="superseded"
        and not dropped.get("lease") and not dropped.get("unit")
        and failed["state"]=="failed" and failed.get("reason")=="no_completion"
        and failed.get("unit")==last["request"] and failed.get("lease") and failed.get("ended")
        and last["role"]=="responder" and interrupted_response(last)
        and len({t["source"] for t in replies})==2
        and all(t["epoch"]==view.epoch and t["source"] in last["manifest"]["shown"]
                and not any(t.get(k) for k in ("out","notice","delivered","parts","partial",
                                               "pending","result")) for t in replies)
    )


def response_history(view, units, report):
    """Only a closed, failed reply with no output or attempt can be isolated."""
    last = units[-1]
    if not interrupted_response(last):
        return False
    receipt = hashed(last["receipt"])
    anchor = hashed([report["generation"], report["continuity_digest"], view.grant,
                     view.epoch, receipt])
    if report["generation"] == review.JOIN.generation:
        return (view.epoch == review.JOIN.epoch and receipt == review.JOIN.receipt
                and anchor == review.JOIN.anchor and joined_history(view, units))
    if not any(a.generation == report["generation"] and a.epoch == view.epoch
               and a.receipt == receipt and a.anchor == anchor for a in review.APPROVED):
        return False

    def owned(kind):
        return [r.data for r in view.items(kind).values() if r.data.get("grant") == view.grant]

    prior = units[:-1]
    requests = {u["request"] for u in prior}
    actions, tickets = owned("action"), owned("reply")
    if len(tickets) != 1 or owned("part") or owned("followup"):
        return False
    ticket = tickets[0]
    return (
        ticket.get("state") == "failed" and ticket.get("reason") == "no_completion"
        and ticket.get("epoch") == view.epoch and ticket.get("unit") == last["request"]
        and ticket.get("ended") is not None and ticket.get("lease") is not None
        and not any(ticket.get(k) for k in ("composed", "delivered", "partial", "pending", "parts", "result"))
        and len(requests) == len(prior) == len(actions)
        and last["request"] not in requests
        and all(u["role"] == "monolith" and u["provider"] == "deepseek"
                and u["epoch"] == view.epoch and u["state"] == "completed"
                and u["accounting"] == "known" and u.get("presented") and not u.get("cancel_at")
                and u["receipt"]["state"] == "completed" and u["receipt"]["calls"] == 1
                and u["receipt"]["remote_end"] and u["receipt"]["harness_end"]
                and u["receipt"].get("usage") for u in prior)
        and {a["request"] for a in actions} == requests
        and all(a.get("role") == "monolith" and a.get("state") == "finished"
                and a.get("result") is not None and not a.get("pending")
                and not a.get("partial") for a in actions)
    )


def notes_history(view, units, report):
    """The last notes request followed an acknowledged reply. Nothing is requeued."""
    a = review.NOTES
    if not (report["generation"] == a.generation and view.epoch == a.epoch
            and len(units) == 32 and interrupted_auxiliary(units[-1], "notes")
            and parent_matches(a.generation, report["continuity_digest"], view.grant,
                               a.parent, hashed(units[-1]["receipt"]))):
        return False

    def owned(kind):
        return [r.data for r in view.items(kind).values() if r.data.get("grant") == view.grant]

    before, answer, notes = units[:30], units[30], units[31]
    jobs, replies, parts = owned("action"), owned("reply"), owned("part")
    if len(replies) != 1 or len(parts) != 2 or owned("followup"):
        return False
    withdrawn = before[3]
    done = before[:3] + before[4:]
    return (
        len({u["request"] for u in units}) == len(units)
        and all(u.get("epoch") == a.epoch for u in units)
        and all(u["role"] == "monolith" and u["provider"] == "deepseek" for u in before)
        and withdrawn.get("accounting") == "withdrawn" and withdrawn.get("presented") is None
        and withdrawn["receipt"].get("calls") == 0
        and all(u["state"] == "completed" and u["accounting"] == "known" for u in (*done, answer))
        and answer["role"] == "responder" and answer["provider"] == "codex"
        and answer["thread"] == notes["thread"]
        and len(jobs) == len(done) and {x.get("request") for x in jobs} == {u["request"] for u in done}
        and all(x.get("role") == "monolith" and x.get("epoch") == a.epoch
                and x["state"] in ("finished", "failed", "cancelled")
                and (x["state"] != "finished" or x.get("result")) for x in jobs)
        and all(x.get("epoch") == a.epoch and x.get("unit") != notes["request"]
                and not x.get("partial") and not x.get("pending") for x in replies + parts)
        and replies[0].get("unit") == answer["request"] and replies[0]["state"] == "sent"
        and not replies[0].get("grouped_into") and replies[0].get("out") and replies[0].get("notice")
        and all(x.get("purpose") == "share" and x.get("index") == x.get("total") == 1 for x in parts)
        and {x["state"] for x in parts} == {"sent", "skipped"}
        and all(x.get("out") and x.get("notice") if x["state"] == "sent"
                else x.get("reason") == "tool_expired" for x in parts)
    )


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
    retry = retry_history(view, units, report)
    responder = response_history(view, units, report)
    notes = notes_history(view, units, report)
    if report["generation"] == review.JOIN.generation and not responder:
        return None
    if report["generation"] == review.NOTES.generation and not notes:
        return None
    recap = idle_recap(u) or retry
    if recap and not retry and (len(units) != 1 or report["generation"] <= GENERATION
                  or any(x.data.get("grant") == view.grant
                         for kind in ("action", "reply", "part")
                         for x in view.items(kind).values())):
        return None
    if not (
        (recap or responder or notes or lost_terra(r) and u["role"] == "monolith")
        and not any(x for k, x in pending.items() if k not in ("unit", "unmetered"))
        and pending["unit"] == pending["unmetered"] == [req]
        and u["epoch"] == view.epoch == report["epoch"]
        and u["state"] == u["accounting"] == "unknown"
        and u["provider"] == "codex"
        and u.get("wire_hash")
        and u.get("presented")
        and u.get("ended_at")
        and u["reserved_at"] <= u["presented"] <= u["ended_at"]
        and (retry or responder or notes or u.get("cancel_at") and u["presented"] <= u["cancel_at"] <= u["ended_at"])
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
        report["generation"], report["continuity_digest"], view.grant,
        review.NOTES.parent if notes else review.JOIN.parent
        if report["generation"] == review.JOIN.generation else PARENT, hashed(r)
    ):
        return None
    result = evidence(
        report["generation"],
        report["continuity_digest"],
        view.grant,
        view.epoch,
        req,
        hashed(r),
        hashed(posts),
        len(posts),
        recap=recap,
        responder=responder,
        notes=bool(notes),
    )
    if (responder or notes) and review.for_proof(result) is None:
        return None
    return result if not retry or hashed(result) == RETRY_PROOF else None


def eligible(report, obj):
    """Do not change the global preflight result or unlock any other kind of launch."""
    if obj.get("schema") == public_read.SCHEMA:
        return public_read.eligible(report, obj)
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
    from . import managed_period as owner
    from . import period_cadence as cadence
    from . import period_service, period_status

    carry = info["carry"]
    folder = private(path.parent / ("span-" + uid(carry["span"])), True)
    auth, end = owner.read(folder / "authority"), owner.read(folder / "closed")
    parent = auth["terms"]
    g = Grant.load(info["authority"])
    gen = seal["generation"]
    approval = review.for_proof(proof)
    notes = approval is review.NOTES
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
        and parent["until"] == end["until"] == carry["until"] == (
            approval.until if notes or approval is review.JOIN else UNTIL)
        and (public_read.explicit(parent) if notes else sharing.explicit(parent) if gen == GENERATION else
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
    if "notes" in proof or gen == review.NOTES.generation:
        require(notes and gen == approval.generation and seal["epoch"] == approval.epoch
                and auth["stamp"] == approval.parent and end["ended"] == approval.closed
                and hashed([info, frame, seal, auth, end]) == approval.outer
                and seal["compatibility"]["prefix"]["sha256"] == NOTES_PREFIX
                and hashed(rec) == approval.receipt and response_notice(rec)
                and ticket["role"] == "notes" and n == 32 and s["started"] == 3
                and carry["isolated_tokens"] == approval.prior_holds * TERRA_HOLD
                and carry["inbox_start"] == public_read.INBOX
                and [i for i, x in enumerate(rows, 1) if x["withdrawn"]] == [4]
                and m["sent"] == len(attempts) == 2 and len(list(path.glob("mail-receipt-*"))) == 2
                and hashed(ticket) == "2cd6dffaa46ffee8de27f043a4e252faa40f5c67d2e47ff88ee4b1cb82c520dd"
                and hashed(attempts) == "73954aaa5ee08444f19fb94a69ad6baeda660d2e4b33245b01d08a914c49867c",
                "hold_notes")
    elif gen == review.JOIN.generation:
        require(approval is review.JOIN and seal["epoch"] == approval.epoch
                and hashed(parent) == approval.parent and public_hold(parent)
                and review.for_terms(parent) is review.NOTES and end["ended"] == approval.closed
                and hashed([info, frame, seal, auth, end]) == approval.outer
                and seal["compatibility"]["prefix"]["sha256"] == JOIN_PREFIX
                and hashed(rec) == approval.receipt and response_notice(rec)
                and ticket["role"] == "responder" and n == 54 and s["started"] == 4
                and carry["isolated_tokens"] == approval.prior_holds * TERRA_HOLD
                and carry["inbox_start"] == public_read.INBOX
                and [i for i, x in enumerate(rows, 1) if x["withdrawn"]] == [53]
                and not attempts and not m["sent"] and not any(path.glob("mail-receipt-*"))
                and hashed(ticket) == "182209d9faba45ba7815be910bd9465c7268f80da85775267a8e13df8a307c6b", "hold_research")
    elif "responder" in proof:
        require(approval and gen == approval.generation and seal["epoch"] == approval.epoch
                and hashed(parent) == approval.parent and public_hold(parent)
                and hashed([info, frame, seal, auth, end]) == approval.outer
                and end["ended"] == approval.closed and response_notice(rec)
                and hashed(rec) == approval.receipt and ticket["role"] == "responder"
                and carry.get("isolated_tokens", 0) == approval.prior_holds * TERRA_HOLD
                and not any(x["withdrawn"] for x in rows) and not any(path.glob("mail-receipt-*")),
                "hold_response")
    elif recap:
        if retry_notice(rec):
            require(
                gen == RETRY_GENERATION and hashed(parent) == RETRY_PARENT
                and public_hold(parent) and hashed(proof) == RETRY_PROOF
                and hashed([info, frame, seal, auth, end]) == RETRY_OUTER
                and s["started"] == 2 and n == 7 and seal["epoch"] == 31
                and all(not x["withdrawn"] for x in rows[:5]) and rows[5]["withdrawn"]
                and carry["isolated_tokens"] == 2 * TERRA_HOLD,
                "hold_retry",
            )
        else:
            require(cadence.explicit(parent) and parent["allow"] == cadence.READ
                    and n == 1 and s["started"] == 1 and recap_timeout(rec), "hold_recap")
    if recap or approval:
        require(
            type(g) is PublicGrant and g.rest_ms == 0 and g.web_reads == UNLIMITED
            and carry.get("reading") == parent.get("reading") and parent.get("reading")
            and (notes or not attempts and not m["sent"] and not s.get("web")
                 and ticket["role"] == ("recap" if recap else "responder"))
            and ticket["effort"] == "high" and ticket["receive"] == 2048
            and ticket["inactivity_ms"] == 63000 and ticket["policy"] == g.fingerprint,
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
            responder=bool(approval) and not notes,
            notes=notes,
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
    if p and p.get("schema") == public_read.PROOF:
        return public_read.stage(view, report, grant)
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
    approval = review.for_proof(p)
    require(
        grant.purpose == "private"
        and grant.managed_image
        and grant.paired_dm
        and grant.policy_version == MIXED
        and grant.initiative_limit == UNLIMITED
        and grant.terra_spent >= TERRA_HOLD
        and (type(grant) is PublicGrant) == (p.get("recap") is True or bool(approval))
        and (not approval or grant.terra_spent >= (approval.prior_holds + 1) * TERRA_HOLD
             and grant.until_ms <= approval.until * 1000 and grant.rest_ms == 0
             and grant.web_reads == UNLIMITED)
        and (approval is not review.NOTES or grant.terra_spent == NOTES_TERRA
             and grant.flash_paid_micro == NOTES_PAID and grant.native_history)
        and (approval is not review.JOIN or grant.terra_spent == JOIN_TERRA
             and grant.flash_paid_micro == JOIN_PAID and grant.research_inbox)
        and (not p.get("recap") or grant.terra_spent >= 2 * TERRA_HOLD)
        and (hashed(p) != RETRY_PROOF or grant.terra_spent >= 3 * TERRA_HOLD)
        and grant.id != view.grant
        and report.get("isolate") == hashed(p)
        and p == finding(view, current),
        "hold_replay",
    )
    return p


def record(journal, proof):
    if proof is None:
        return
    if proof.get("schema") == public_read.PROOF:
        return public_read.record(journal, proof)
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
