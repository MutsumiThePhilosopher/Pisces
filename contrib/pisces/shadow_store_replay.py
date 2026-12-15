"""Verify optional shadow updates through native receipts, including hard stops."""

import argparse
from contextlib import closing, contextmanager
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time

from duplex_replay import wait_for
from prediction_replay import event
from runtime import PROFILE, RunOptions, request, serve
from shadow_store import ShadowStore
from shadow_subject_store import SubjectBudgetStore

SUBJECT = "calendar-source"
GROUPS = {SUBJECT: "local", "neighbor": "local"}


@contextmanager
def controller(state, manifest=None, *, crash=None, automatically=False, predictor="table", file_workbench=None,
               subject_budget=False, file_confirmations=False):
    state.mkdir(mode=0o700, exist_ok=True)
    args = [sys.executable, PROFILE / "runtime.py", "--state", state, "run",
            "--model", "script", "--predictor", predictor]
    if not automatically:
        args.append("--replay")
    if manifest is not None:
        args += ["--shadow-enrollment", manifest]
    if subject_budget:
        args.append("--shadow-subject-budget")
    if file_workbench is not None:
        args += ["--file-workbench", file_workbench]
    if file_confirmations:
        args.append("--file-confirmations")
    if crash:
        args = [sys.executable, __file__, "--worker", state, manifest, crash]
    with (state / "launcher.log").open("a") as log:
        process = subprocess.Popen(args, stdout=log, stderr=log)

        def ask(command, **values):
            return request(state / "control.sock", {"command": command, **values}, timeout=5)

        try:
            wait_for(process, lambda: ask("status"))
            yield process, ask
        finally:
            if process.poll() is None:
                assert ask("stop")["status"] == "stopping"
                assert process.wait(timeout=20) == 0


def push(ask, kind, identifier, value, *, subject=SUBJECT, version=1):
    result = ask("event", event=event(kind, identifier, value, subject=subject, version=version, at=int(time.time())))
    assert result["status"] == "applied"


def grant(ask, version, allowed, subject=SUBJECT):
    push(ask, "grant", f"grant-{subject}-{version}", {"action": "check", "allowed": allowed}, subject=subject, version=version)


def appointment(ask, subject, version, found, *, future=0):
    identifier = f"{subject}-{version}"
    now = int(time.time())
    if version == 1:
        grant(ask, 1, True, subject)
        push(ask, "health", f"health-{subject}", {"healthy": True}, subject=subject)
    push(ask, "expectation", identifier, {"label": "Shadow verification", "due": now + future - 1}, subject=subject, version=version)
    push(ask, "lookup", f"workbench-{identifier}", {"expected_version": version, "found": found}, subject=subject, version=version)
    return identifier


def candidate(process, ask, target):
    return wait_for(process, lambda: next((item for item in ask("status")["candidates"]
                                          if item["expectation"] == target and item["action"] == "check"), None))["id"]


def regular(state, manifest):
    with controller(state, manifest) as (process, ask):
        first = candidate(process, ask, appointment(ask, SUBJECT, 1, True))
        receipt = ask("settle", candidate=first)
        start = ask("status")["shadow"]
        assert receipt["observed"] == "confirmation_found" and start["updates"] == 1
        assert start["p_found"] == {SUBJECT: .775, "neighbor": .5}
        assert ask("settle", candidate=first) == receipt and ask("status")["shadow"] == start
        outside = candidate(process, ask, appointment(ask, "unlisted", 1, True))
        assert ask("settle", candidate=outside)["status"] == "applied"
        assert ask("status")["shadow"]["sha256"] == start["sha256"]
        pending = candidate(process, ask, appointment(ask, SUBJECT, 2, True))
        grant(ask, 2, False)
        revoked = ask("settle", candidate=pending)
        assert revoked["reason"] == "revoked_or_ungranted" and ask("status")["shadow"]["sha256"] == start["sha256"]

    with controller(state) as (process, ask):
        grant(ask, 3, True)
        without_enrollment = candidate(process, ask, appointment(ask, SUBJECT, 3, False))
        assert ask("settle", candidate=without_enrollment)["status"] == "applied"
        assert "shadow" not in ask("status")

    with controller(state, manifest) as (process, ask):
        resumed = ask("status")["shadow"]
        assert resumed["updates"] == 1 and resumed["sha256"] == start["sha256"]
        later = candidate(process, ask, appointment(ask, SUBJECT, 4, False))
        forecast = next(row["prediction"] for row in ask("status")["candidates"] if row["id"] == later)
        assert forecast["source"] == "transition_table" and forecast["p_found"] == 0
        assert ask("settle", candidate=later)["observed"] == "confirmation_missing"
        updated = ask("status")["shadow"]
        assert updated["updates"] == 2 and updated["p_found"]["neighbor"] == .5
        assert updated["p_found"][SUBJECT] < .5

    with closing(sqlite3.connect(state / "control.sqlite3")) as db, db:
        checkpoint = json.loads(db.execute("SELECT body FROM shadow_checkpoint").fetchone()[0])
        assert sorted(row[0] for row in db.execute("SELECT candidate FROM shadow_applied")) == sorted((first, later))
        checkpoint["sha256"] = "damaged"
        db.execute("UPDATE shadow_checkpoint SET body=?", (json.dumps(checkpoint),))
    with controller(state, manifest) as (process, ask):
        assert ask("status")["shadow"]["last_error"] == "shadow checkpoint digest mismatch"
        fifth = candidate(process, ask, appointment(ask, SUBJECT, 5, True))
        assert ask("settle", candidate=fifth)["status"] == "applied"
        assert ask("status")["shadow"]["last_error"] == "shadow checkpoint digest mismatch"
    return {"first_update": start, "reopened": resumed, "second_update": updated, "baseline_forecast": forecast,
            "unlisted_applied_but_ignored": True, "revoked_disposition": revoked["reason"],
            "disabled_epoch_ignored": True, "corrupt_checkpoint_held_factual_receipt_applied": True}


def crash_trial(state, manifest, point):
    with controller(state, manifest, crash=point) as (process, ask):
        identifier = candidate(process, ask, appointment(ask, SUBJECT, 1, True))
        try:
            ask("settle", candidate=identifier)
        except (OSError, json.JSONDecodeError):
            pass
        else:
            raise AssertionError("the crash fixture returned a completion response")
        assert process.wait(timeout=12) == -signal.SIGKILL
    with closing(sqlite3.connect(state / "control.sqlite3")) as db:
        stored = json.loads(db.execute("SELECT body FROM shadow_checkpoint").fetchone()[0])
        count_at_crash = stored["body"]["updates"]
        assert count_at_crash == db.execute("SELECT count(*) FROM shadow_applied").fetchone()[0]
        persisted = json.loads(db.execute("SELECT body FROM receipts WHERE id=?", (identifier,)).fetchone()[0])
    assert persisted["status"] == "applied"
    assert count_at_crash == int(point == "after-shadow")
    with controller(state, manifest) as (_, ask):
        recovered = ask("status")["shadow"]
        assert recovered["updates"] == 1
        assert ask("settle", candidate=identifier) == persisted
        assert ask("status")["shadow"] == recovered
    return {"point": point, "counter_before_reopen": count_at_crash, "receipt_at_crash": persisted["status"],
            "counter_after_reopen": recovered["updates"], "repeat_did_not_change_checkpoint": True}


def inject_crash(state, manifest, point):
    subject_budget = point in {"before-subject-budget", "after-subject-budget"}
    store_type = SubjectBudgetStore if subject_budget else ShadowStore
    original = store_type.advance

    def before_recording(store):
        committed = store.ledger.db.execute("SELECT 1 FROM effects WHERE action='check'").fetchone()
        if committed is None:
            return original(store)
        if point.startswith("after-"):
            original(store)
        os.kill(os.getpid(), signal.SIGKILL)

    store_type.advance = before_recording
    serve(state, RunOptions(model="script", replay=True, shadow_groups=json.loads(manifest.read_text()), shadow_subject_budget=subject_budget))


def experiment(root):
    manifest = root / "enrolled.json"
    manifest.write_text(json.dumps(GROUPS) + "\n", encoding="utf-8")
    report = {"protocol": "headlong-shadow-receipt-v1", "regular": regular(root / "regular", manifest),
              "crashes": [crash_trial(root / point, manifest, point) for point in ("before-shadow", "after-shadow")]}
    with controller(root / "automatic", manifest, automatically=True) as (process, ask):
        appointment(ask, SUBJECT, 1, True, future=4)

        def first_automatic_update():
            view = ask("status")["shadow"]
            return view if view.get("updates") == 1 else None

        report["automatic"] = wait_for(process, first_automatic_update)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", nargs=3, help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.umask(0o077)
    if args.worker:
        state, manifest, point = args.worker
        inject_crash(Path(state), Path(manifest), point)
        return
    with tempfile.TemporaryDirectory(prefix="pisces-shadow-store-") as scratch:
        root = args.evidence.resolve() if args.evidence else Path(scratch)
        if args.evidence:
            root.mkdir(mode=0o700, parents=True)
        report = json.dumps(experiment(root), indent=2) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
