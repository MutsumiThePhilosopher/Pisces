"""Measure WAL reader retention and actual SQLITE_FULL in isolated workbenches."""

import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile

from file_replay import counts, prepare
from file_workbench import FileGateway
from ledger import Ledger
from prediction_replay import NOW


def long_reader(state):
    path = state / "control.sqlite3"
    state.mkdir(mode=0o700)
    with closing(Ledger(path).db) as writer:
        writer.execute("PRAGMA wal_autocheckpoint=0")
        writer.execute("PRAGMA busy_timeout=0")
        writer.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as reader:
            reader.execute("BEGIN")
            before = reader.execute("SELECT count(*) FROM audit").fetchone()[0]
            with writer:
                writer.executemany("INSERT INTO audit(kind,body) VALUES (?,?)", (("fixture", "x" * 400),) * 128)
            visible_to_writer = writer.execute("SELECT count(*) FROM audit").fetchone()[0]
            during = reader.execute("SELECT count(*) FROM audit").fetchone()[0]
            pinned = tuple(writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone())
            retained = path.with_name(path.name + "-wal").stat().st_size
            reader.rollback()
        released = tuple(writer.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone())
        recovered = path.with_name(path.name + "-wal").stat().st_size
        with closing(sqlite3.connect(state / "restored.sqlite3")) as restored:
            writer.backup(restored)
            after = restored.execute("SELECT count(*) FROM audit").fetchone()[0]
            integrity = restored.execute("PRAGMA integrity_check").fetchone()[0]
        return {"before_reader": before, "during_reader": during, "visible_to_writer": visible_to_writer,
                "restored_rows": after, "checkpoint_while_pinned": pinned, "checkpoint_released": released,
                "retained_wal_bytes": retained, "released_wal_bytes": recovered, "backup_integrity": integrity}


def full_storage(state, stage):
    state.mkdir(mode=0o700)
    path = state / "control.sqlite3"
    ledger = Ledger(path)
    with closing(ledger.db) as db:
        candidate = prepare(ledger)
        gateway = FileGateway.open(ledger, state, "keyed")
        condition = "INSERT ON file_signouts" if stage == "signout" else "UPDATE ON file_signouts WHEN NEW.status='received'"
        db.execute("CREATE TABLE pressure(payload BLOB)")
        db.execute(f"CREATE TRIGGER induced_full BEFORE {condition} BEGIN INSERT INTO pressure VALUES(zeroblob(4194304)); END")
        pages = db.execute("PRAGMA page_count").fetchone()[0]
        max_pages = db.execute(f"PRAGMA max_page_count={pages + 2}").fetchone()[0]
        try:
            ledger.settle(candidate["id"], NOW)
        except sqlite3.OperationalError as error:
            if error.sqlite_errorname != "SQLITE_FULL":
                raise
            observed = error.sqlite_errorname
        else:
            raise RuntimeError("expected real SQLite allocation to hit the lab page limit")
        after_failure = counts(db, state)
        assert not db.in_transaction
    with closing(sqlite3.connect(path)) as repair:
        repair.execute("PRAGMA max_page_count=2147483646")
        repair.execute("DROP TRIGGER induced_full")
        repair.commit()
    restored = Ledger(path)
    with closing(restored.db) as db:
        gate = FileGateway.open(restored, state)
        recovered = gate.recover(NOW + 1, retry=True)
        after_recovery = counts(db, state)
        integrity = db.execute("PRAGMA integrity_check").fetchone()[0]
    return {"failed_stage": stage, "page_count_before": pages, "fault_page_cap": max_pages, "sqlite_error": observed,
            "after_failure": after_failure, "recovered": recovered,
            "after_recovery": after_recovery, "integrity": integrity}


def experiment(directory):
    return {"protocol": "local-sqlite-pressure-v1", "sqlite": sqlite3.sqlite_version,
            "reader": long_reader(directory / "long-reader"),
            "full_on_signout": full_storage(directory / "full-signout", "signout"),
            "full_on_receipt": full_storage(directory / "full-receipt", "receipt")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="pisces-storage-replay-") as temp:
        directory = args.evidence.resolve() if args.evidence else Path(temp)
        if args.evidence:
            directory.mkdir(mode=0o700, parents=True)
        report = json.dumps(experiment(directory), indent=2) + "\n"
    if args.output:
        args.output.write_text(report)
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
