"""Fail-closed review of an interrupted, *unsubmitted* private Monolith prompt.

A local adapter slot can be opened before the exact-byte presentation test.
No provider request exists for that slot. Never retry a claim or a submission.
A manual continuation archives the rejected attempt against the same period.
"""
from __future__ import annotations

import os
from pisces_h01 import library, native_model
from pisces_h01.codec import fields, hashed, number, require
from . import interval, night_review, projection_stop, slack_pair, vault


def proof(path, state, guard):
    """Bind the closed prefix, including a possible earlier charged discard."""
    fields(guard, ("previous", "attempted"))
    previous = state["previous"]
    rounds = state["completed"]
    seq = previous + rounds
    lost = state.get("abandoned", 0)
    used = state["reserved"]
    require(state.get("direct") is True and state["priority"] and not state["active"]
            and state.get("closed") and state["closed"]["reason"] == "interrupted"
            and not state.get("rejected_prompts") and not state["sent_external"]
            and not state["private_dm"]["received"] and not state["dialogs"]
            and 0 < rounds == state["complete_rounds"] and not state["totals"]["unmetered"]
            and state["attempted"] == rounds+1+int(bool(lost)) < state["limit"]
            and state["totals"]["calls"] + lost == used <= state["requests"]-native_model.CALLS
            and state.get("issue"), "not_presentation_stop")
    issue = fields(state["issue"], ("category", "controller", "submitted"))
    control = native_model.failure_report(issue["controller"])
    require(issue["category"] == "trial_failed" and control["phase"] == "dispatch"
            and control["category"] == "missing_receipt" and control["paused"] == 1
            and control["reserved"] == 1 and number(issue["submitted"], 0, 0, integer=True) == 0,
            "not_presend")
    head = interval.read(path, "grant")
    prior = head.get("completed", 0)
    reserved = head.get("reserved", 0)
    require(prior == 0 and reserved == lost and
            (not lost or path.name == "resume-01" and (path/"discarded").is_file()),
            "mixed_handover")
    turn = rounds+1
    begin = fields(interval.read(path, f"begin-{turn:02}"), ("start", "session"))
    window = library.validate_window(begin["session"])
    end = state["closed"]["ended"]
    require(guard["previous"] == seq == state["last"]["checkpoint"] and
            state["last"]["finished"]+state["rest_seconds"] <= begin["start"]
            <= guard["attempted"] <= end < state["until"] and
            window["round"] == turn and window["limit"] == state["limit"] and
            window["requests_left"] == state["requests"]-used and
            window["rest_seconds"] == state["rest_seconds"] and
            window["seconds_left"] <= state["until"]-begin["start"], "different_window")
    poll = fields(interval.read(path, "last-poll"), ("count", "start", "finished", "decision", "calls"))
    require(poll["decision"] == "no-new-message" and poll["calls"] == 0 and poll["count"] > 0
            and state["start"] <= poll["start"] <= poll["finished"] <= begin["start"],
            "uncertain_message")
    names = {"grant", "closed", "last-poll", "interruption"}
    if lost:
        names.update(("discarded", "unsealed-guard"))
    names.update(f"begin-{i:02}" for i in range(1, turn+1))
    names.update(f"result-{i:02}" for i in range(1, turn))
    names.update(f"call-{i:03}" for i in range(reserved+1, used+1))
    require({p.name for p in path.iterdir() if not p.name.startswith("resume-")} == names,
            "unexpected_receipt")
    ledger = {name: interval.read(path, name) for name in sorted(names)}
    return dict(previous=seq, reserved=used, until=state["until"], ended=end,
                evidence=hashed([ledger, guard, state["start"], state["requests"]]))


def inspect(slot, base, path, state, guard):
    receipt = proof(path, state, guard)
    seq = receipt["previous"]
    require(state["pending"] and state["resumptions"] == int(bool(state.get("abandoned")))
            and vault.generation(base/"checkpoints", vault.classic_limit(base)) == seq
            and not any(os.path.lexists(base/f"{k}-{seq+1:02}.json") for k in ("follow", "dialog")),
            "uncertain_checkpoint")
    prefix = night_review.review(slot, True, measured=True, pending=guard)
    require(prefix["verified"] and prefix["closed"] and prefix["real"] is state["real"] and
            not any(prefix[k] for k in ("paused", "stop_requested", "running")), "inactive_grant")
    rows = prefix["reconciled"]["measurements"]
    control = state["issue"]["controller"]
    presented = seq + sum(interval.read(base, p.name)["presentations"]-1 for p in base.glob("dialog-*.json"))
    require(len(rows) == seq and control["ledger"] == sum(
                row[k]["calls"] for row in rows for k in ("native", "auxiliary"))
            and control["presentations"] == presented+1, "uncertain_ledger")
    if state["real"]:
        with slack_pair.Store().locked() as store:
            projection_stop.no_exchange(store, state["start"])
    return receipt
