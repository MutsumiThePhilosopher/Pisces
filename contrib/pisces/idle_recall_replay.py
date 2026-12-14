"""Compare unattended idle wakes under matched current context and differing histories."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import time

from attention import RECALL_WINDOW, RESOURCE_MAX_AGE
from attention_replay import seed, settle
from ledger import Ledger
from test_replay import Instance


def prepare(state, *, recounted=False, load=None):
    state.mkdir(mode=0o700)
    now = int(time.time())
    ledger = Ledger(state / "control.sqlite3", attention="competition")
    first_expiry = None
    measurement_age = RESOURCE_MAX_AGE - 9
    with closing(ledger.db):
        seed(ledger, load, now=now, measurement_age=measurement_age)
        if recounted:
            times = (now - 290, now - 280)
            for at in times:
                assert settle(ledger, at)["action"] == "associate"
            first_expiry = times[0] + RECALL_WINDOW + 1
        if load is not None:
            first_expiry = now - measurement_age + RESOURCE_MAX_AGE + 1
    return first_expiry


def read_audit(state, kind):
    database = state / "control.sqlite3"
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        return [(seq, json.loads(body)) for seq, body in db.execute(
            "SELECT seq,body FROM audit WHERE kind=? ORDER BY seq", (kind,))]


def surface(status):
    return {key: status[key] for key in ("condition", "options", "notes")}


def wake_at(state):
    return int((state / "run" / "pisces.wake_at").read_text())


def observed(run, trigger, *, timeout=18):
    match = run.wait(lambda s: next((c for c in s["candidates"]
                                    if c["epoch"] == s["epoch"] and c["trigger"] == trigger), None), timeout=timeout)
    result = run.receipt(match)
    assert result["status"] == "applied" and match["condition"] == "no_appointment"
    return {"trigger": trigger, "action": result["action"], "receipt_at": result["at"],
            "winner": match["workspace"]["consumed"]["source"],
            "prior_recalls": match["workspace"]["repeat_recalls"], "candidate": match["id"]}


def idle(state, *, mode, recounted=False, load=None, watch_timer=False):
    first_expiry = prepare(state, recounted=recounted, load=load)
    run = Instance(state)
    try:
        status = run.start(attention=mode)
        first = observed(run, "startup")
        due = wake_at(state)
        result = {"surface": surface(status), "startup": first, "initial_wake_after_seconds": due - first["receipt_at"]}
        if mode == "idle-recall":
            plans = [row for _, row in read_audit(state, "idle_review")]
            assert plans[-1]["wake_at"] == due
            result["initial_reason"] = plans[-1]["reason"]
            if first_expiry:
                assert plans[-1]["reason"] == "journal_bid_reopens" and due == first_expiry
            else:
                assert plans[-1]["reason"] == "journal_followup"
        else:
            assert 57 <= result["initial_wake_after_seconds"] <= 60
        if not watch_timer:
            return result
        later = observed(run, "timer", timeout=76)
        assert later["receipt_at"] >= due and later["action"] == "associate"
        starts = dict((row["id"], seq) for seq, row in read_audit(state, "prediction"))
        left, right = starts[first["candidate"]], starts[later["candidate"]]
        intervening = [row for seq, row in read_audit(state, "event") if left < seq < right]
        assert not intervening
        result.update(timer=later, timer_elapsed_seconds=later["receipt_at"] - first["receipt_at"],
                      intervening_input_events=len(intervening))
        return result
    finally:
        run.close()


def parked(state):
    run = Instance(state)
    try:
        run.start(attention="idle-recall", replay=True)
        first = observed(run, "startup")
        assert first["action"] == "rest"
        assert not (state / "run" / "pisces.wake_at").exists()
        plans = [row for _, row in read_audit(state, "idle_review")]
        assert plans[-1]["reason"] == "no_journal_bid" and plans[-1]["wake_at"] is None
        time.sleep(2)
        assert not any(c["trigger"] == "timer" for c in run.ask("status")["candidates"])

        run.event("grant", "authorize-check", {"action": "check", "allowed": True}, subject="incoming")
        run.event("health", "incoming-healthy", {"healthy": True}, subject="incoming")
        due = int(time.time()) + 6
        run.event("expectation", "incoming-after-idle", {"label": "Upcoming fixture", "due": due}, subject="incoming")
        current = run.candidate(trigger="timer", action="check", expectation="incoming-after-idle")
        assert current["condition"] == "overdue"
        assert not run.ask("status")["effects"]
        return {"startup": first, "initial_wake": plans[-1]["wake_at"], "quiet_observation_seconds": 2,
                "late_arriving_deadline_reached": True}
    finally:
        run.close()


def experiment(directory):
    fresh = idle(directory / "fresh", mode="idle-recall")
    cooled = idle(directory / "recent", mode="idle-recall", recounted=True, watch_timer=True)
    loaded = idle(directory / "loaded", mode="idle-recall", load=99, watch_timer=True)
    baseline = idle(directory / "fixed-clock", mode="competition", recounted=True, watch_timer=True)
    assert fresh["surface"] == cooled["surface"] == baseline["surface"]
    assert fresh["startup"]["action"] == "associate" and fresh["startup"]["prior_recalls"] == 0
    assert cooled["startup"]["action"] == loaded["startup"]["action"] == baseline["startup"]["action"] == "rest"
    assert cooled["startup"]["prior_recalls"] == baseline["startup"]["prior_recalls"] == 2
    assert cooled["timer"]["prior_recalls"] == 1
    return {"protocol": "unattended-idle-recall-v1", "fresh": fresh, "cooled": cooled, "loaded": loaded,
            "fixed_clock": baseline, "parked": parked(directory / "parked"), "matched_visible_frame": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    args.evidence.mkdir(mode=0o700, parents=True)
    result = experiment(args.evidence)
    with (args.evidence / "replay.json").open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
