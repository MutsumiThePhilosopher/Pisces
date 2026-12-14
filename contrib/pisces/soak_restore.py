"""Open an independent online snapshot and reconcile a closed simulation window."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import time

from soak_effects import audit, require
from soak_window import window


def snapshot(source, directory):
    directory.mkdir(mode=0o700)
    target = directory/"restored.sqlite3"
    deadline = time.monotonic()+10

    def limit(status, remaining, total):
        if time.monotonic() > deadline:
            raise TimeoutError("online backup took too long")

    with closing(sqlite3.connect(source.resolve().as_uri()+"?mode=ro", uri=True)) as src:
        with closing(sqlite3.connect(target)) as dst:
            src.backup(dst, pages=128, progress=limit)
            require(dst.execute("PRAGMA journal_mode=DELETE").fetchone() == ("delete",),
                    "cannot make a standalone copy")
    require(set(directory.iterdir()) == {target}, "unexpected sidecars in copy")
    return target


def verify_trajectory(db, stream, count):
    """Do not expect the still-running projection to end at the sample."""
    cursor = iter(db.execute("SELECT seq,kind,body FROM audit ORDER BY seq"))
    receipts = iter(db.execute("SELECT body FROM receipts ORDER BY rowid LIMIT ?", (count,)))
    seen = entries = 0
    digest = sha256()
    for line in stream:
        if not line.endswith(b"\n"):
            break
        projected = json.loads(line)
        if projected.get("source") != "pisces-ledger":
            continue
        entry = next(cursor, None)
        require(entry is not None, "projection passed snapshot")
        seq, kind, body = entry
        require(seq == entries+1 and seq == projected.get("audit_seq")
                and kind == projected.get("kind") and body == projected.get("content"),
                "ledger and projection disagree")
        entries += 1
        digest.update(line)
        if kind == "receipt":
            require(next(receipts, None) == (body,), "unmatched receipt")
            seen += 1
            if seen == count:
                return dict(audit_through=seq, verified_receipts=seen,
                            projection_sha256=digest.hexdigest())
    raise ValueError("projection incomplete at sample")


def check(target, trajectory, sample, origin):
    with closing(sqlite3.connect(target.resolve().as_uri()+"?mode=ro", uri=True)) as db:
        require(db.execute("PRAGMA integrity_check").fetchall() == [("ok",)], "integrity")
        require(db.execute("PRAGMA foreign_key_check").fetchone() is None, "references")
        version, identity = db.execute("SELECT sqlite_version(),sqlite_source_id()").fetchone()
        first = db.execute("SELECT body FROM audit WHERE kind='startup' ORDER BY seq LIMIT 1").fetchone()
        require(first is not None and json.loads(first[0])["source_id"] == origin["sqlite_source_id"],
                "different SQLite writer")
        result = audit(db, sample)
        with trajectory.open("rb") as stream:
            projection = verify_trajectory(db, stream, sample["receipts"])
        return dict(reader_version=version, reader_source_id=identity, integrity="ok",
                    writer_source_id=origin["sqlite_source_id"], **projection, **result)


def restore(directory, output, seconds):
    state = directory/"state"
    summary = window(directory/"samples.jsonl", seconds)
    origin = json.loads((directory/"preflight.json").read_text())
    target = snapshot(state/"control.sqlite3", output)
    trajectory, = (state/"trajectories").glob("*/trajectory.jsonl")
    checked = check(target, trajectory, summary["last_sample"], origin)
    return dict(window=summary, restored=checked,
                snapshot_sha256=sha256(target.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seconds", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(restore(args.source, args.output, args.seconds), indent=2))
