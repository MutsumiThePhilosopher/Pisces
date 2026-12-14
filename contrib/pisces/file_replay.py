"""Exercise file effects across hard crashes at each durable boundary."""

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile

from cognition import decision_for
from file_workbench import FileGateway
from ledger import Ledger
from prediction_replay import NOW, event

CRASH_EXIT = 86


def prepare(ledger):
    for action in ("check", "continue"):
        ledger.ingest(event("grant", f"allow-{action}", {"action": action, "allowed": True}))
    ledger.ingest(event("health", "health", {"healthy": True}))
    ledger.ingest(event("expectation", "friday", {"label": "Friday", "due": NOW}))
    for action in ("check", "continue"):
        snapshot = ledger.snapshot("timer", NOW)
        decision = decision_for(snapshot, "script")
        assert decision["action"] == action
        candidate = ledger.propose(snapshot, decision, NOW)
        if action == "check":
            ledger.settle(candidate["id"], NOW)
    return candidate


def begin(state, mode, fault):
    ledger = Ledger(state / "control.sqlite3")
    with closing(ledger.db):
        candidate = prepare(ledger)
        gate = FileGateway.open(ledger, state, mode)

        def checkpoint(point):
            if point == fault:
                os._exit(CRASH_EXIT)

        gate.checkpoint = checkpoint
        ledger.settle(candidate["id"], NOW)
    raise RuntimeError("the intended file effect boundary was not reached")


def counts(db, state):
    signouts = db.execute("SELECT status,attempts,witness FROM file_signouts ORDER BY rowid").fetchall()
    candidate_effects = db.execute("SELECT count(*) FROM effects WHERE action='continue'").fetchone()[0]
    return {"signouts": len(signouts), "dispatch_attempts": sum(row[1] for row in signouts),
            "files": len(list((state / "file-effects").glob("*.json"))),
            "receipts_recorded": sum(row[2] is not None for row in signouts),
            "received_unconsumed": sum(row[0] == "received" for row in signouts),
            "receipts_consumed": candidate_effects, "unknown": sum(row[0] == "unknown" for row in signouts)}


def crash_replay(state, mode, fault, *, expiry=False, revoke=False, late=False, tamper=False):
    state.mkdir(mode=0o700)
    process = subprocess.run([sys.executable, __file__, "--crash", str(state), mode, fault],
                             capture_output=True, text=True, timeout=15)
    if process.returncode != CRASH_EXIT:
        raise RuntimeError(f"expected hard exit, got {process.returncode}: {process.stderr}")
    path = state / "control.sqlite3"
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
        before = counts(db, state)
    now = NOW + (31 if expiry else 1)
    ledger = Ledger(path)
    with closing(ledger.db):
        gate = FileGateway.open(ledger, state)
        candidate_id, = ledger.db.execute("SELECT id FROM candidates ORDER BY rowid DESC LIMIT 1").fetchone()
        if revoke:
            ledger.ingest(event("grant", "revoke-continue", {"action": "continue", "allowed": False}, version=2, at=now))
        if tamper:
            witness_path, = (state / "file-effects").glob("*.json")
            witness = json.loads(witness_path.read_text())
            witness["call_id"] = "different-call"
            witness_path.write_text(json.dumps(witness))
        recovered = gate.recover(now, retry=True)
        after_recover = counts(ledger.db, state)
        if late:
            issue = ledger.db.execute("SELECT body FROM file_signouts").fetchone()[0]
            ledger.ingest(event("expectation", "monday", {"label": "Monday", "due": now + 60}, version=2, at=now))
            # The isolated backend completes the original in-flight call after local takeover.
            gate.world.execute(json.loads(issue))
            gate.recover(now + 1)
        replayed = ledger.settle(candidate_id, now + 2)
        after_replay = counts(ledger.db, state)
        assert after_replay["files"] <= 1 and after_replay["receipts_consumed"] <= 1
        return {"backend": mode, "crash": fault, "exit_code": process.returncode, "before": before,
                "recovery_results": recovered, "after_recover": after_recover, "repeat": replayed,
                "after_repeat": after_replay, "current_expectation": ledger.snapshot("status", now)["target"]["id"]}


def gate_replay(state, mode, *, budget=None, paused=False):
    state.mkdir(mode=0o700)
    ledger = Ledger(state / "control.sqlite3")
    with closing(ledger.db):
        candidate = prepare(ledger)
        gate = FileGateway.open(ledger, state, mode, budget)
        if paused:
            gate.pause(NOW, True)
        receipt = ledger.settle(candidate["id"], NOW)
        current = counts(ledger.db, state)
    reopened = Ledger(state / "control.sqlite3")
    with closing(reopened.db):
        settings = FileGateway.open(reopened, state).status()
    return {"receipt": receipt, "after": current, "settings_after_restart": settings}


def experiment(directory):
    scenarios = {
        "before_signout": crash_replay(directory / "before", "keyed", "before-signout"),
        "keyed_replay": crash_replay(directory / "keyed-replay", "keyed", "after-signout"),
        "keyed_reconcile": crash_replay(directory / "keyed-effect", "keyed", "after-effect"),
        "query_reconcile": crash_replay(directory / "query-effect", "query", "after-effect"),
        "query_unknown": crash_replay(directory / "query-unknown", "query", "after-signout"),
        "query_late": crash_replay(directory / "query-late", "query", "after-signout", late=True),
        "recorded_unconsumed": crash_replay(directory / "receipt", "keyed", "after-receipt"),
        "committed_before_reply": crash_replay(directory / "consumed", "keyed", "after-consume"),
        "expired_key": crash_replay(directory / "expiry", "keyed", "after-signout", expiry=True),
        "foreign_witness": crash_replay(directory / "foreign-witness", "query", "after-effect", tamper=True),
        "revoked_after_signout": crash_replay(directory / "revoked", "keyed", "after-signout", revoke=True),
        "draft_only": gate_replay(directory / "draft", "draft"),
        "budget_exhausted": gate_replay(directory / "budget", "keyed", budget=0),
        "paused": gate_replay(directory / "pause", "keyed", paused=True),
    }
    return {"protocol": "isolated-file-signout-v1", "scenarios": scenarios}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--crash", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.umask(0o077)
    if args.crash:
        state, mode, boundary = args.crash
        begin(Path(state), mode, boundary)
        return
    with tempfile.TemporaryDirectory(prefix="pisces-file-replay-") as temp:
        root = args.evidence.resolve() if args.evidence else Path(temp)
        if args.evidence:
            root.mkdir(mode=0o700, parents=True)
        report = json.dumps(experiment(root), ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(report)
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
