"""Exercise the subject-budget shadow through native settlement and recovery."""

import argparse
from contextlib import closing
import json
import math
import os
from pathlib import Path
import signal
import sqlite3

from ledger import Ledger
from prediction import FOUND
from prediction_replay import NOW
from shadow_capacity_replay import native_sample
from shadow_replay import stage, submit
from shadow_store import ShadowStore
from shadow_store_replay import SUBJECT, appointment, candidate, controller, grant

HISTORY = "history-source"
GROUPS = dict.fromkeys((SUBJECT, HISTORY, "neighbor"), "local")


def check(process, ask, subject, version, found):
    identifier = candidate(process, ask, appointment(ask, subject, version, found))
    receipt = ask("settle", candidate=identifier)
    assert receipt["status"] == "applied"
    return receipt


def toggles(state, manifest):
    with controller(state, manifest) as (process, ask):
        check(process, ask, HISTORY, 1, True)
        assert ask("status")["shadow"]["updates"] == 1

    with controller(state, manifest, subject_budget=True) as (process, ask):
        first = ask("status")["shadow"]["subject_budget"]
        assert first["updates"] == 0 and first["cursor"] == 1 and set(first["p_found"].values()) == {.5}
        receipt = check(process, ask, SUBJECT, 1, True)
        running = ask("status")["shadow"]
        learned = running["subject_budget"]
        assert running["updates"] == 2 and learned["updates"] == 1 and learned["p_found"][SUBJECT] == .775
        assert ask("settle", candidate=receipt["candidate"]) == receipt
        check(process, ask, "outside", 1, True)
        pending = candidate(process, ask, appointment(ask, SUBJECT, 2, True))
        grant(ask, 2, False)
        revoked = ask("settle", candidate=pending)
        assert revoked["reason"] == "revoked_or_ungranted"
        assert ask("status")["shadow"]["subject_budget"] == learned

    with controller(state, manifest) as (process, ask):
        grant(ask, 3, True)
        check(process, ask, SUBJECT, 3, True)
        ordinary = ask("status")["shadow"]
        assert ordinary["updates"] == 3 and "subject_budget" not in ordinary

    with controller(state) as (process, ask):
        check(process, ask, SUBJECT, 4, True)
        assert "shadow" not in ask("status")

    with controller(state, manifest, subject_budget=True) as (process, ask):
        reopened = ask("status")["shadow"]
        resumed = reopened["subject_budget"]
        assert reopened["updates"] == 3 and resumed["cursor"] == 3
        for key in ("updates", "sha256", "p_found"):
            assert resumed[key] == learned[key]
        check(process, ask, SUBJECT, 5, False)
        final = ask("status")["shadow"]
        challenger = final["subject_budget"]
        assert final["updates"] == 4 and challenger["updates"] == 2
        assert math.isclose(challenger["p_found"][SUBJECT], .34875)
        assert challenger["p_found"][HISTORY] == challenger["p_found"]["neighbor"] == .5

    with closing(sqlite3.connect(state / "control.sqlite3")) as db, db:
        checkpoint = json.loads(db.execute("SELECT body FROM shadow_subject_budget").fetchone()[0])
        checkpoint["sha256"] = "damaged"
        db.execute("UPDATE shadow_subject_budget SET body=?", (json.dumps(checkpoint),))
    with controller(state, manifest, subject_budget=True) as (process, ask):
        check(process, ask, SUBJECT, 6, True)
        degraded = ask("status")["shadow"]
        assert degraded["updates"] == 5 and degraded["last_error"] is None
        assert degraded["subject_budget"]["last_error"] == "shadow checkpoint digest mismatch"

    return {"on_first_enable": first, "first_receipt": running, "after_resume": reopened, "second_receipt": final,
            "corrupt_checkpoint_incumbent_applied": degraded, "revoked_skipped": True, "outside_skipped": True}


def crash_trial(state, manifest, point):
    with controller(state, manifest, crash=point) as (process, ask):
        identifier = candidate(process, ask, appointment(ask, SUBJECT, 1, True))
        try:
            ask("settle", candidate=identifier)
        except (OSError, json.JSONDecodeError):
            pass
        else:
            raise AssertionError("checkpoint interruption returned a settlement response")
        assert process.wait(timeout=12) == -signal.SIGKILL
    with closing(sqlite3.connect(state / "control.sqlite3")) as db:
        primary = json.loads(db.execute("SELECT body FROM shadow_checkpoint").fetchone()[0])["body"]
        challenger = json.loads(db.execute("SELECT body FROM shadow_subject_budget").fetchone()[0])["body"]
        receipt = json.loads(db.execute("SELECT body FROM receipts WHERE id=?", (identifier,)).fetchone()[0])
    assert receipt["observed"] == FOUND and primary["updates"] == 1
    count_before = int(point == "after-subject-budget")
    assert challenger["updates"] == count_before
    incumbent_after_gap = 1
    if point == "before-subject-budget":
        with controller(state, manifest) as (process, ask):
            check(process, ask, "neighbor", 1, True)
            disabled = ask("status")["shadow"]
            assert disabled["updates"] == 2 and "subject_budget" not in disabled
        incumbent_after_gap = 2
    with controller(state, manifest, subject_budget=True) as (_, ask):
        repaired = ask("status")["shadow"]
        assert repaired["updates"] == incumbent_after_gap and repaired["subject_budget"]["updates"] == 1
        assert repaired["subject_budget"]["cursor"] == incumbent_after_gap
        assert repaired["subject_budget"]["p_found"]["neighbor"] == .5
        assert ask("settle", candidate=identifier) == receipt
        assert ask("status")["shadow"] == repaired
    return {"interruption": point, "factual_receipt": receipt["status"], "incumbent_at_interruption": primary["updates"],
            "subject_budget_at_interruption": count_before, "incumbent_after_gap": incumbent_after_gap,
            "subject_budget_after_reopen": repaired["subject_budget"]["updates"]}


def refused_write():
    ledger = Ledger(":memory:", replay=True)
    with closing(ledger.db):
        store = ShadowStore(ledger, GROUPS, subject_budget=True)
        store.advance()
        with ledger.db:
            ledger.db.execute("""CREATE TEMP TRIGGER deny_subject_budget BEFORE UPDATE ON shadow_subject_budget
                                 BEGIN SELECT RAISE(ABORT,'shadow comparison write refused'); END""")
        stage(ledger, SUBJECT, 1, True, NOW)
        row = submit(ledger, "check", NOW)
        receipt = ledger.settle(row["id"], NOW)
        store.advance()
        failed = store.status()
        assert receipt["observed"] == FOUND and failed["updates"] == 1
        assert failed["subject_budget"]["updates"] == 0
        assert failed["subject_budget"]["last_error"] == "shadow comparison write refused"
        with ledger.db:
            ledger.db.execute("DROP TRIGGER deny_subject_budget")
        store.advance()
        repaired = store.status()
        assert repaired["updates"] == repaired["subject_budget"]["updates"] == 1
        assert repaired["subject_budget"]["last_error"] is None
        store.advance()
        assert repaired == store.status()
    return {"write_refused": failed, "retry": repaired}


def experiment(directory):
    manifest = directory / "enrolled.json"
    manifest.write_text(json.dumps(GROUPS) + "\n", encoding="utf-8")
    native = directory / "wide"
    native.mkdir(mode=0o700)
    comparison = native_sample(native, subject_budget=True)
    expected = comparison["final"]
    assert list(expected["p_found"].values()).count(.5) == 5
    assert set(expected["subject_budget"]["p_found"].values()) == {.89875}
    return {"protocol": "native-shadow-subject-budget-v1", "wide": comparison,
            "toggles": toggles(directory / "toggles", manifest),
            "crashes": [crash_trial(directory / point, manifest, point)
                        for point in ("before-subject-budget", "after-subject-budget")],
            "transaction_retry": refused_write()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    args.evidence.mkdir(mode=0o700, parents=True)
    result = experiment(args.evidence)
    with (args.evidence / "replay.json").open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
