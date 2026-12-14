"""Restore a quiescent fixture into a fresh directory with writes paused."""

import argparse
from contextlib import closing
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile

from continuity_replay import candidate as current_candidate
from file_replay import CRASH_EXIT, counts
from shadow_store_replay import GROUPS, SUBJECT, appointment, controller, push


def backup_db(source, target):
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as src, closing(sqlite3.connect(target)) as dst:
        src.backup(dst)
        if dst.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError("invalid source database")


def inventory(directory):
    return {str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(directory.rglob("*")) if path.is_file() and path != directory / "manifest.json"}


def copy_payload(source, target, *, sqlite_backup=False):
    database = source / "control.sqlite3"
    if database.is_symlink() or not database.is_file():
        raise ValueError("invalid database path")
    if sqlite_backup:
        backup_db(database, target / database.name)
    else:
        shutil.copyfile(database, target / database.name)
    for name in ("file-effects", "file-confirmations"):
        witnesses = source / name
        if witnesses.exists():
            if witnesses.is_symlink() or not witnesses.is_dir():
                raise ValueError("invalid witness directory")
            (target / name).mkdir(mode=0o700)
            for witness in witnesses.glob("*.json"):
                if not witness.is_file() or witness.is_symlink():
                    raise ValueError("invalid witness")
                shutil.copyfile(witness, target / name / witness.name)
    pointer = source / "trajectory.id"
    if pointer.exists():
        if pointer.is_symlink() or not pointer.is_file():
            raise ValueError("invalid trajectory pointer")
        shutil.copyfile(pointer, target / pointer.name)
        trajectories = source / "trajectories"
        if trajectories.is_symlink() or any(path.is_symlink() for path in trajectories.rglob("*")):
            raise ValueError("invalid trajectory path")
        shutil.copytree(trajectories, target / trajectories.name)


def bundle_from_stopped_fixture(source, bundle):
    with (source / "pisces.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bundle.mkdir(mode=0o700)
        copy_payload(source, bundle, sqlite_backup=True)
    manifest = inventory(bundle)
    (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def pause_restored_gate(db, remaining_budget):
    if db.execute("PRAGMA integrity_check").fetchone() != ("ok",):
        raise ValueError("invalid restored database")
    row = db.execute("SELECT budget FROM file_workbench WHERE singleton=1").fetchone()
    if row is None:
        raise ValueError("missing file gate")
    budget, = row
    if budget is not None and (type(budget) is not int or budget < 0):
        raise ValueError("invalid source budget")
    if remaining_budget is not None:
        spent, = db.execute("SELECT count(*) FROM file_signouts").fetchone()
        if type(remaining_budget) is not int or not 0 <= remaining_budget <= sys.maxsize - spent:
            raise ValueError("invalid remaining budget")
        limit = spent + remaining_budget
        budget = limit if budget is None else min(limit, budget)
    db.execute("UPDATE file_workbench SET paused=1, budget=? WHERE singleton=1", (budget,))
    if db.execute("SELECT paused,budget FROM file_workbench WHERE singleton=1").fetchone() != (1, budget):
        raise ValueError("file gate was not paused")


def restore_fixture(bundle, destination, *, remaining_budget=None):
    """Restore a trusted cold fixture under a private parent, paused before publication."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    if bundle.is_symlink() or any(path.is_symlink() for path in bundle.rglob("*")):
        raise ValueError("linked recovery bundle")
    expected = json.loads((bundle / "manifest.json").read_text())
    if inventory(bundle) != expected:
        raise ValueError("recovery bundle checksums differ")
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        staged = Path(tmp) / "paused"
        staged.mkdir(mode=0o700)
        copy_payload(bundle, staged)
        if inventory(staged) != expected:
            raise ValueError("copied recovery payload differs")
        with closing(sqlite3.connect(staged / "control.sqlite3")) as db, db:
            pause_restored_gate(db, remaining_budget)
        staged.rename(destination)


def settle_current(process, ask, action, target):
    selected = current_candidate(process, ask, action, target)
    return selected["id"], ask("settle", candidate=selected["id"])


def file_inventory(state):
    return {entry.name: hashlib.sha256(entry.read_bytes()).hexdigest() for entry in (state / "file-effects").glob("*.json")}


def native_trial(root, enrolled):
    root.mkdir(mode=0o700)
    source, bundle, target = (root / name for name in ("source", "bundle", "target"))
    with controller(source, enrolled, file_workbench="keyed") as (process, ask):
        push(ask, "grant", "allow-file", {"action": "continue", "allowed": True})
        first = appointment(ask, SUBJECT, 1, False)
        assert settle_current(process, ask, "check", first)[1]["status"] == "applied"
        completed, receipt = settle_current(process, ask, "continue", first)
        second = appointment(ask, SUBJECT, 2, False)
        assert settle_current(process, ask, "check", second)[1]["status"] == "applied"
        pending = current_candidate(process, ask, "continue", second)["id"]
        before = ask("status")
        assert before["shadow"]["updates"] == 2 and len(before["file_workbench"]["signouts"]) == 1
        try:
            bundle_from_stopped_fixture(source, bundle)
        except BlockingIOError:
            assert not bundle.exists()
        else:
            raise AssertionError("running fixture allowed a cold bundle")

    original_files = file_inventory(source)
    original_database = hashlib.sha256((source / "control.sqlite3").read_bytes()).hexdigest()
    assert receipt["status"] == "applied" and len(original_files) == 1
    manifest = bundle_from_stopped_fixture(source, bundle)
    restore_fixture(bundle, target)
    with controller(target, enrolled) as (process, ask):
        view = ask("status")
        shadow = view["shadow"]
        assert view["epoch"] == before["epoch"] + 1 and shadow["sha256"] == before["shadow"]["sha256"]
        assert view["file_workbench"]["paused"] and file_inventory(target) == original_files
        assert ask("settle", candidate=completed) == receipt
        stale = ask("settle", candidate=pending)
        assert stale["reason"] == "old_epoch"
        assert ask("reconcile-file")["outcomes"] == [] and file_inventory(target) == original_files
        assert "continue" not in ask("status")["options"]
        assert ask("resume-file")["paused"] is False
        resumed, new_receipt = settle_current(process, ask, "continue", second)
        assert resumed != pending and new_receipt["status"] == "applied"
        assert len(file_inventory(target)) == 2 and file_inventory(source) == original_files
    assert hashlib.sha256((source / "control.sqlite3").read_bytes()).hexdigest() == original_database
    return {"bundle_files": sorted(manifest), "active_source_refused": True, "first_effect_round_trip": True,
            "shadow_updates_preserved": shadow["updates"], "checkpoint_preserved": True, "old_candidate_reason": stale["reason"],
            "source_ledger_unchanged": True, "source_file_count": len(file_inventory(source)),
            "restored_file_count_after_resume": len(file_inventory(target))}


def unfinished_trial(root, point):
    source, bundle, target = (root / name for name in ("source", "bundle", "target"))
    source.mkdir(mode=0o700, parents=True)
    crashed = subprocess.run([sys.executable, str(Path(__file__).with_name("file_replay.py")), "--crash", str(source),
                              "keyed", point], capture_output=True, text=True, timeout=15)
    if crashed.returncode != CRASH_EXIT:
        raise RuntimeError(f"expected stopped fixture: {crashed.stderr}")
    with closing(sqlite3.connect(source / "control.sqlite3")) as db:
        before = counts(db, source)
    bundle_from_stopped_fixture(source, bundle)
    restore_fixture(bundle, target)
    with controller(target) as (_, ask):
        view = ask("status")["file_workbench"]
        signout, = view["signouts"]
        assert view["paused"]
        ask("reconcile-file")
        assert ask("status")["file_workbench"]["signouts"] == [signout]
    with closing(sqlite3.connect(target / "control.sqlite3")) as db:
        after = counts(db, target)
    assert before["dispatch_attempts"] == after["dispatch_attempts"]
    assert before["files"] == after["files"]
    if point == "after-effect":
        assert signout["status"] == "consumed" and after["receipts_consumed"] == 1
    else:
        assert signout["status"] == "unknown" and signout["reason"] == "file_paused" and after["receipts_consumed"] == 0
    return {"point": point, "before": before, "after": after, "restored_status": signout["status"], "reason": signout["reason"]}


def crossed_witness_trial(root, bundle):
    crossed = root / "wrong-identity"
    target = root / "wrong-target"
    shutil.copytree(bundle, crossed)
    artifact, = (crossed / "file-effects").glob("*.json")
    body = json.loads(artifact.read_text())
    body["call_id"] = "other-call"
    artifact.write_text(json.dumps(body) + "\n", encoding="utf-8")
    (crossed / "manifest.json").write_text(json.dumps(inventory(crossed)) + "\n", encoding="utf-8")
    restore_fixture(crossed, target)
    with controller(target) as (_, ask):
        entry, = ask("status")["file_workbench"]["signouts"]
        assert entry["status"] == "unknown" and entry["reason"] == "file_lookup_uncertain" and entry["attempts"] == 1
    with closing(sqlite3.connect(target / "control.sqlite3")) as db:
        assert counts(db, target)["receipts_consumed"] == 0
    return {"matched_archive_checksums": True, "adopted_receipts": 0, "status": entry["status"], "reason": entry["reason"]}


def experiment(directory):
    enrolled = directory / "enrollment.json"
    enrolled.write_text(json.dumps(GROUPS) + "\n", encoding="utf-8")
    native = native_trial(directory / "native", enrolled)
    interrupted = [unfinished_trial(directory / point, point) for point in ("after-effect", "after-signout")]
    corrupted = directory / "corrupted"
    effect_bundle = directory / "after-effect" / "bundle"
    shutil.copytree(effect_bundle, corrupted)
    artifact, = (corrupted / "file-effects").glob("*.json")
    artifact.write_bytes(b"{}\n")
    blocked = directory / "blocked"
    try:
        restore_fixture(corrupted, blocked)
    except ValueError as error:
        assert not blocked.exists() and str(error) == "recovery bundle checksums differ"
    else:
        raise AssertionError("damaged bundle was restored")
    return {"protocol": "paused-portable-recovery-fixture-v2", "native": native, "interrupted": interrupted,
            "wrong_witness_identity": crossed_witness_trial(directory, effect_bundle),
            "tampered_bundle_rejected_before_target_creation": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix="pisces-portable-") as temporary:
        directory = args.evidence.resolve() if args.evidence else Path(temporary)
        if args.evidence:
            directory.mkdir(mode=0o700, parents=True)
        report = json.dumps(experiment(directory), indent=2) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
