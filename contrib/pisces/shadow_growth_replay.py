"""Measure shadow checkpoint growth and rehearse an atomic legacy upgrade."""

import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from statistics import median
import sys
import time


def benchmark(ledger, groups, replay_type, samples):
    fixture = replay_type(ledger)
    advance = fixture.store.advance
    elapsed = []
    snapshots = []
    readouts = hashlib.sha256()

    def measured_advance():
        started = time.perf_counter_ns()
        advance()
        elapsed.append((time.perf_counter_ns() - started) / 1e6)

    fixture.store.advance = measured_advance
    for index in range(samples):
        subject = tuple(groups)[index % len(groups)]
        snapshot, target, version = fixture.begin(subject)
        fixture.finish(subject, target, version, snapshot, "check", index % 11 < 7)
        assert fixture.store.status()["updates"] == index + 1
        readouts.update(json.dumps(fixture.store.status()["p_found"], sort_keys=True).encode() + b"\n")
        if index + 1 in {1, samples // 4, samples // 2, samples}:
            size = ledger.db.execute("SELECT length(body) FROM shadow_checkpoint").fetchone()[0]
            snapshots.append({"updates": index + 1, "checkpoint_bytes": size,
                              "shadow_write_p50_ms_last_128": round(median(elapsed[-128:]), 5)})
    return {"samples": snapshots, "probabilities": fixture.store.status()["p_found"], "prediction_path_sha256": readouts.hexdigest(),
            "sqlite_logical_bytes": ledger.db.execute("PRAGMA page_count").fetchone()[0] * ledger.db.execute("PRAGMA page_size").fetchone()[0],
            "integrity": ledger.db.execute("PRAGMA integrity_check").fetchone()[0]}


def migrate(ledger, groups, replay_type):
    legacy = json.loads(ledger.db.execute("SELECT body FROM shadow_checkpoint").fetchone()[0])
    old_ids = set(legacy["body"]["used"])
    fixture = replay_type(ledger)
    status = fixture.store.status()
    assert status["last_error"] is None and status["updates"] == len(old_ids)
    assert {row[0] for row in ledger.db.execute("SELECT candidate FROM shadow_applied")} == old_ids

    row = ledger.db.execute("SELECT body FROM receipts WHERE id=?", (min(old_ids),)).fetchone()
    with ledger.db:
        ledger.audit("receipt", **json.loads(row[0]))
    fixture.store.advance()
    assert fixture.store.status()["updates"] == len(old_ids) and fixture.store.status()["sha256"] == status["sha256"]

    fixture.now = ledger.db.execute("SELECT max(json_extract(body,'$.at')) FROM events").fetchone()[0]
    fixture.versions = {subject: ledger.facts(subject)["expectation"]["version"] for subject in groups}
    subject = next(iter(groups))
    snapshot, target, version = fixture.begin(subject)
    candidate = ledger.propose(snapshot, {"action": "check", "model": "script", "reason": "Migration test."}, fixture.now)
    fixture.ingest("lookup", f"witness-{target}", {"expected_version": version, "found": False}, subject, version)
    assert ledger.settle(candidate["id"], fixture.now)["status"] == "applied"
    with ledger.db:
        ledger.db.execute("""CREATE TEMP TRIGGER deny_checkpoint BEFORE UPDATE ON shadow_checkpoint
                          BEGIN SELECT RAISE(ABORT, 'fixture refuses checkpoint'); END""")
    fixture.store.advance()
    assert fixture.store.status()["last_error"] == "fixture refuses checkpoint"
    assert ledger.db.execute("SELECT count(*) FROM shadow_applied").fetchone()[0] == len(old_ids)
    assert ledger.receipt(candidate["id"])["status"] == "applied"
    with ledger.db:
        ledger.db.execute("DROP TRIGGER deny_checkpoint")
    fixture.store.advance()
    assert fixture.store.status()["updates"] == len(old_ids) + 1 and fixture.store.status()["last_error"] is None
    return {"legacy_updates": len(old_ids), "migrated_probabilities": status["p_found"], "duplicate_ignored": True,
            "factual_receipt_retained_during_index_rollback": True, "updates_after_retry": fixture.store.status()["updates"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--profile", type=Path, help="archived Pisces source directory for the historical comparison")
    parser.add_argument("--samples", type=int, default=2048)
    parser.add_argument("--upgrade-from", type=Path)
    args = parser.parse_args()
    if args.samples < 16:
        parser.error("at least sixteen receipts are required")
    if args.profile:
        sys.path.insert(0, str(args.profile.resolve()))
    from ledger import Ledger
    from shadow_prequential import GROUPS, Replay

    os.umask(0o077)
    directory = args.evidence.resolve()
    directory.mkdir(mode=0o700, parents=True)
    path = directory / "control.sqlite3"
    if args.upgrade_from:
        with closing(sqlite3.connect(args.upgrade_from.resolve().as_uri() + "?mode=ro", uri=True)) as source:
            with closing(sqlite3.connect(path)) as destination:
                source.backup(destination)
    ledger = Ledger(path, replay=True, predictor="experience")
    with closing(ledger.db):
        report = migrate(ledger, GROUPS, Replay) if args.upgrade_from else benchmark(ledger, GROUPS, Replay, args.samples)
    (directory / "replay.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
