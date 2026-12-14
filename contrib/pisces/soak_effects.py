"""Check closed exercise windows against the append-only simulator ledger."""

import argparse
from contextlib import closing
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sqlite3
from statistics import median

from soak_window import window


def require(valid, reason):
    if not valid:
        raise ValueError(reason)


def audit(db, sample):
    n = sample["exercise_count"]
    require(n > 0 and n == sample["finished_exercises"], "unfinished window")
    start = datetime.fromisoformat(sample["start_utc"]).timestamp()
    end = datetime.fromisoformat(sample["last_sample_utc"]).timestamp()
    count = sample["receipts"]
    require(type(count) is int and count > 0, "invalid prefix")
    # Slice before joining. Later completions must not repair a truncated prefix.
    receipts = db.execute("""
        WITH prefix AS (SELECT id,body,rowid AS ordinal FROM receipts ORDER BY rowid LIMIT ?)
        SELECT p.id, p.body, c.body, e.subject, e.expectation, e.action, e.observed
        FROM prefix p LEFT JOIN candidates c USING(id)
        LEFT JOIN effects e ON e.candidate=p.id ORDER BY p.ordinal
    """, (count,)).fetchall()
    require(len(receipts) == count, "short ledger")
    subject = "calendar-source"
    tasks = {}
    digest = hashlib.sha256()
    for version in range(1,n+1):
        key = f"soak-{version}"
        pair = db.execute("SELECT id,body FROM events WHERE disposition='applied' AND id IN (?,?) ORDER BY seq",
                          (key,f"world-{version}")).fetchall()
        require(len(pair) == 2, "missing input")
        expected, lookup = [json.loads(raw) for _,raw in pair]
        for identifier, raw in pair:
            digest.update(raw.encode()+b"\n")
            item = json.loads(raw)
            require(item["id"] == identifier and item["version"] == version and item["subject"] == subject
                    and start <= item["at"] <= end, "input scope")
        due = expected["value"]["due"]
        found = bool(version%2)
        require(expected["kind"] == "expectation" and due == expected["at"]+3
                and lookup["kind"] == "lookup" and lookup["value"]["expected_version"] == version
                and lookup["value"]["found"] is found, "fixture mismatch")
        required = [("check","confirmation_found")] if found else [
            ("check","confirmation_missing"), ("continue","backup_prepared")]
        tasks[key] = dict(due=due, required=required, times=[], epochs=[])
    effects = 0
    for row in receipts:
        key, raw, proposal, actor, target, action, observed = row
        digest.update(json.dumps(list(row), separators=(",",":")).encode()+b"\n")
        require(proposal is not None, "missing proposal")
        r,c = json.loads(raw),json.loads(proposal)
        require(key == r["candidate"] == c["id"] and r["action"] == c["action"]
                and start <= r["at"] <= end and 1 <= r["epoch"] <= sample["epoch"], "receipt mismatch")
        if r["status"] != "applied" or r["action"] not in ("check","continue"):
            require(action is None, "unexpected effect")
            continue
        require(actor == subject == r["subject"] == c["subject"] and target in tasks
                and c["expectation"] == target and action == r["action"]
                and observed == r["observed"], "effect mismatch")
        task = tasks[target]
        require(task["required"] and task["required"].pop(0) == (action,observed), "wrong outcome or order")
        lag = r["at"] - task["due"]
        require(lag >= 0 and (not task["times"] or lag >= task["times"][-1]), "invalid latency")
        task["times"].append(lag)
        task["epochs"].append(r["epoch"])
        effects += 1
    require(effects == sample["effect_count"] and not any(t["required"] for t in tasks.values()),
            "missing effects")
    latency = [t["times"][-1] for t in tasks.values()]
    return dict(ledger_sha256=digest.hexdigest(), verified_exercises=n, verified_effects=effects,
                due_to_completion_seconds=latency, median_seconds=median(latency), max_seconds=max(latency),
                first_check_epochs=[t["epochs"][0] for t in tasks.values()],
                sampled_cpu_seconds_per_verified_exercise=round(sample["sampled_process_cpu_seconds"]/n,4),
                sampled_cpu_seconds_per_effect=round(sample["sampled_process_cpu_seconds"]/effects,4))


def report(root, seconds):
    result = window(root/"samples.jsonl", seconds)
    sample = result["last_sample"]
    preflight = json.loads((root/"preflight.json").read_text())
    require(preflight["utc"] == sample["start_utc"] and preflight["model"] == sample["model"]
            and preflight["network_scope"] == sample["network_scope"] == "loopback-only"
            and preflight["gpu_device_visible"] is False, "unmatched environment")
    path = (root/"state/control.sqlite3").resolve()
    with closing(sqlite3.connect(path.as_uri()+"?mode=ro",uri=True)) as db:
        db.execute("BEGIN")
        result["verified"] = audit(db, sample)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seconds", default=3630, type=int)
    args = parser.parse_args()
    print(json.dumps(report(args.directory,args.seconds), indent=2))
