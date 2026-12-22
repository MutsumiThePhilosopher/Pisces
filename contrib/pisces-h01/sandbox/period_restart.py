"""One foreground restart for an operator-reviewed, fully sealed interruption.

Preflight and start derive identical terms from the slot under its normal lock.
No provider, new credit, credentials, Slack calls or timers in this planner.
"""
import os
import time

from pisces_h01.codec import canonical, hashed, key, require, uid
from pisces_h01.config import private
from pisces_h01.continuity import restart_review as review
from pisces_h01.continuity.policy import TERRA_HOLD, UNLIMITED
from . import managed_period as owner, period_epoch as epoch, period_refresh as refresh
from . import period_resume as resume
from . import period_read_resume as public_read, period_service, period_span as span


def studies(since, now, boundary):
    """Include every paid exercise after the verified closure, including partial runs."""
    from . import deep_trial as trial
    rows = []
    for path in private(trial.ROOT, True).iterdir():
        if not (path / "trial").exists():
            continue
        record = owner.read(private(path, True) / "trial")
        start = record["until_ms"] - trial.STUDY * 1000
        if start >= since * 1000:
            require(record["live"] is True and (path / "report").is_file(), "study_incomplete")
            rows.append((start, uid(path.name)))
    require(rows, "new_study_required")
    return refresh.evidence([ident for _, ident in sorted(rows)], since, now, boundary)


def terms(report, book, now):
    proof = report.get("terminal_review")
    if public_read.for_proof(proof):
        return public_read.terms(report, book, now)
    approval = review.for_proof(proof)
    parent = book.prior
    require(approval and report["generation"] == approval.generation
            and hashed(parent) == approval.parent and book.end == resume.PHASE
            and book.isolated_tokens == approval.prior_holds * TERRA_HOLD,
            "restart_not_reviewed")
    require(approval.authorized <= now <= approval.until - span.MINIMUM, "restart_window")
    notes = approval is review.NOTES
    obj = dict(parent, schema=resume.SCHEMA, allow=review.NOTES_ALLOW if notes else review.ALLOW,
               id=key("reviewed-restart", approval.proof), predecessor_span=parent["id"],
               previous=report["last_grant"], generation=report["generation"],
               prefix=report["prefix"]["sha256"], until=approval.until,
               reviewed=approval.proof)
    if approval is review.JOIN:
        obj.update(allow=review.JOIN_ALLOW, agency=review.JOIN_MODE)
    elif not notes:
        debit = studies(approval.closed, now, book.receipt)
        obj.update(study=debit["trials"][-1], refresh=debit)
    balance = refresh.charged(book.spent(parent), obj)
    obj.update(balance.terms(unlimited=True))
    require(resume.inherited(obj, parent, now) and resume.eligible(report, obj)
            and len(canonical(obj).encode()) <= 2048, "restart_scope")
    return obj


def run(slot, base, guard, report, *, check, binding=None):
    """An explicit start must still pass the original full admission path."""
    require(period_service.parent(base, guard) and report.get("owner") == "continuity"
            and report.get("personal") and not report["ready"]
            and not any(report.get(k) for k in ("old_incomplete", "pending_periods", "automatic_resume",
                                                 "new_calls", "new_effects")), "restart_owner")
    proof = report.get("terminal_review")
    approval = review.for_proof(proof) or public_read.for_proof(proof)
    require(approval is not None, "restart_not_reviewed")
    now = int(time.time())
    book, _ = epoch.reconcile(base, guard, report, now)
    obj = terms(report, book, now)
    require(len(canonical(obj).encode()) <= 2048, "restart_scope")
    fingerprint = hashed(obj)
    require(not os.path.lexists(base / ("span-" + obj["id"])), "span_used")
    if not check:
        require(binding == fingerprint.encode("ascii"), "restart_changed")
    result = span.run(slot, base, guard, report, canonical(obj).encode(), check)
    if check:
        require(result["ok"] and not result["started"] and not result["automatic_resume"]
                and not result["new_calls"] and not result["new_effects"]
                and result["paired_only"] and result["owl"] and result["rest_ms"] == 0
                and result["initiative_limit"] == result["public_reads"] == UNLIMITED
                and (approval is not review.JOIN or result.get("research_inbox") is True
                     and result.get("event_dm") is True and result.get("unified_agency") is False)
                and result["span_until"] == approval.until
                and result["paid_micro_cny"] == obj["paid_micro_cny"]
                and result["terra_spent"] == obj["terra_spent"], "restart_admission")
        result.update(binding=fingerprint, generation=approval.generation,
                      study_micro=refresh.fee(obj),
                      isolated_tokens=book.isolated_tokens + (TERRA_HOLD if resume.explicit(obj) else 0))
    return result
