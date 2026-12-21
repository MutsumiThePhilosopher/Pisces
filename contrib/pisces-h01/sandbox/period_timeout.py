"""One operator-reviewed successor of a specific archived worker timeout.

The immutable seal stays failed. This private deployment pins both the
reviewed parent and the absolute end of the operator's new interval. Neither
the failed action nor an old message is submitted again.
"""

from pisces_h01.codec import hashed, require
from pisces_h01.continuity.actions import timeout_eligible

SCHEMA = "pisces.paired.until/12"
PROOF = "pisces.staged-timeout/1"
ALLOW = "one-reviewed-staged-timeout-same-funds"
GENERATION = 64
PARENT = "bb0503f4665a4282225975459b0968baeb5072a61adaad62a10906ba115d48e6"
EARLIEST = 1797815648
UNTIL = 1797897600  # 2026-12-22 08:00 Asia/Shanghai


def tool_turn(r):
    p = r.get("protocol") or {}
    counts = p.get("counts") or {}
    return (
        r.get("provider") == "deepseek"
        and r.get("state") == "completed"
        and r.get("harness_end") is True
        and r.get("remote_end") is True
        and r.get("calls") == 1
        and r.get("retries") == 0
        and bool(r.get("usage"))
        and p.get("tail") == "tool_calls"
        and counts.get("calls") == 1
        and counts.get("content") == 0
        and type(counts.get("tool")) is int
        and counts["tool"] > 0
    )


def metered_empty(receipt, cap):
    from pisces_h01.continuity.ledger import metered_refusal

    return (
        receipt.get("provider") == "deepseek"
        and receipt.get("reason") == "empty_response"
        and metered_refusal(receipt, cap)
    )


def earlier_empty(unit, services, actions):
    """A prior, separately closed segment yielded a billed empty answer."""
    from pisces_h01.continuity.native import terminal_refusal

    prior = [s for s in services if s["segment"] == unit["segment"]]
    return (
        len(prior) == 1
        and prior[0]["role"] == "monolith"
        and prior[0]["state"] == "closed"
        and prior[0]["reason"] == "proposal_rejected"
        and prior[0]["code"] == 0
        and not prior[0]["errors"]
        and prior[0]["units"][-1:] == [unit["request"]]
        and not any(a["request"] == unit["request"] for a in actions)
        and unit["provider"] == "deepseek"
        and unit["receipt"]["request"] == unit["request"]
        and metered_empty(unit["receipt"], unit["receive"])
        and terminal_refusal(unit)
    )


def review(service, unit, actions, replies):
    """Used only during sealed replay, together with the full service ledger."""
    if not (
        service.get("code") == 1
        and service.get("errors") == ["unverified_tool"]
        and service["jobs"]
        and not replies
        and actions
        and unit["provider"] == "deepseek"
        and unit["state"] == "completed"
        and unit["accounting"] == "known"
        and unit["presented"]
        and not unit.get("cancel_at")
        and tool_turn(unit["receipt"])
    ):
        return None
    a = actions[-1]
    if not (
        timeout_eligible(a)
        and a["request"] == unit["request"]
        and a["id"] == service["jobs"][-1]
        and a["thread"] == unit["thread"] == service["thread"]
        and a["run"] == service["run"]
        and a["epoch"] == unit["epoch"]
        and a["grant"] == unit["grant"]
        and a["revision"] == unit["revision"]
        and a["fence"] == unit["fence"]
        and "timeout" not in a
        and all(
            x["request"] != unit["request"]
            and x["state"] == "finished"
            and x.get("result")
            and not x.get("pending")
            and not x.get("partial")
            for x in actions[:-1]
        )
    ):
        return None
    return a


def parent_matches(generation, state, grant, authority, receipt):
    return (
        generation == GENERATION
        and hashed(["reviewed-timeout/1", generation, state, grant, authority, receipt]) == PARENT
    )


def window(obj, started):
    return (
        obj.get("schema") == SCHEMA
        and obj.get("allow") == ALLOW
        and obj.get("generation") == GENERATION
        and "reviewed" in obj
        and "refresh" not in obj
        and "agency" not in obj
        and type(started) is int
        and EARLIEST <= started < obj["until"] == UNTIL
    )


def inherited(obj, parent, started):
    from . import period_epoch as epoch
    from . import period_refresh as refresh

    return (
        window(obj, started)
        and parent["schema"] == refresh.SCHEMA
        and parent["allow"] == refresh.ALLOW
        and parent["until"] <= started
        and parent.get("owl") == obj.get("owl") == epoch.OWL
        and obj.get("reading") == parent.get("reading")
        and all(obj[k] == parent[k] for k in (*epoch.FIXED, "funding", "context", "study", "pair"))
        and obj["predecessor_span"] == parent["id"]
        and obj["id"] != parent["id"]
    )


def inbox_start(started, block):
    """New mail only. Even at the end of a full block, look back at most 16 h."""
    from .period_span import MAXIMUM

    require(EARLIEST <= started <= block < UNTIL, "timeout_inbox")
    return max(started, block + 10800 - MAXIMUM)
