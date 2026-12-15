"""Measure durable ingress, revocation and stop at 1 Hz and 10 Hz."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
import json
import math
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time

from duplex_replay import wait_for
from ledger import encode
from prediction_replay import event
import runtime

SAMPLE_SECONDS = 12
RATES = (1, 10)


def measured_controller(state, projection):
    original = runtime.Controller

    class MeasuredController(original):
        def __init__(self, directory, options):
            super().__init__(directory, options)
            ingest = self.ledger.ingest

            def timed(record):
                started = time.monotonic_ns()
                result = ingest(record)
                committed = time.monotonic_ns()
                with (directory / "commits.jsonl").open("a") as output:
                    output.write(encode({"id": record["id"], "started_ns": started, "committed_ns": committed,
                                         "status": result["status"]}) + "\n")
                return result

            self.ledger.ingest = timed

    runtime.Controller = MeasuredController
    runtime.serve(state, runtime.RunOptions(model="script", replay=True, file_workbench="keyed", projection=projection))


def percentile(values):
    ordered = sorted(values)
    return {name: round(ordered[math.ceil(len(ordered) * fraction) - 1], 3) if ordered else None
            for name, fraction in (("p50", .50), ("p95", .95), ("p99", .99), ("max", 1.0))}


def trial(directory, rate, projection):
    directory.mkdir(mode=0o700)
    socket = directory / "control.sock"
    with (directory / "launcher.log").open("w") as log:
        worker = subprocess.Popen([sys.executable, __file__, "--controller", str(directory), "--projection", projection],
                                  stdout=log, stderr=log)
        try:
            def ask(command, **fields):
                return runtime.request(socket, {"command": command, **fields}, timeout=8)

            wait_for(worker, lambda: ask("status"))
            now = int(time.time())
            for action in ("check", "continue"):
                ask("event", event=event("grant", f"grant-{action}", {"action": action, "allowed": True}, at=now))
            ask("event", event=event("health", "availability", {"healthy": True}, at=now))
            ask("event", event=event("expectation", "friday", {"label": "Friday", "due": now - 1}, at=now))

            def candidate(action):
                return wait_for(worker, lambda: next((row for row in ask("status")["candidates"]
                                                     if row["action"] == action and row["expectation"] == "friday"), None))

            check = candidate("check")
            assert ask("settle", candidate=check["id"])["observed"] == "confirmation_missing"
            pending = candidate("continue")
            start = time.monotonic()

            def ingress(record):
                sent = time.monotonic_ns()
                try:
                    status = ask("event", event=record)["status"]
                except BlockingIOError:
                    status = "connect_backpressure"
                except TimeoutError:
                    status = "ack_unknown"
                return {"id": record["id"], "sent_ns": sent, "ack_ns": time.monotonic_ns(), "status": status}

            revoke_task = None
            ordinary = []
            with ThreadPoolExecutor(max_workers=6) as pool:
                for index in range(rate * SAMPLE_SECONDS):
                    time.sleep(max(0, start + index / rate - time.monotonic()))
                    tick = int(time.time())
                    if index == rate * SAMPLE_SECONDS // 2:
                        revocation = event("grant", "revoke", {"action": "continue", "allowed": False}, version=2, at=tick)
                        revoke_task = pool.submit(ingress, revocation)
                    record = event("note", f"ordinary-{index}", {"text": "Independent observation."},
                                   subject="workspace-notes", version=index + 1, at=tick)
                    ordinary.append(pool.submit(ingress, record))
                revocation = revoke_task.result()
                ordinary = [task.result() for task in ordinary]
            # Older versions that reached the serial writer later remain acknowledged as superseded.
            rejection = (ask("settle", candidate=pending["id"])["reason"]
                         if revocation["status"] == "applied" else "revocation_unconfirmed")
            status = ask("status")
            stop_started = time.monotonic_ns()
            assert ask("stop")["status"] == "stopping"
            stop_ack = time.monotonic_ns()
            assert worker.wait(timeout=25) == 0
            assert not socket.exists()
            try:
                ask("settle", candidate=pending["id"])
            except (FileNotFoundError, ConnectionRefusedError):
                pass
            else:
                raise AssertionError("stopped controller still accepts requests")
            path = directory / "control.sqlite3"
            with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
                post_stop = db.execute("SELECT count(*) FROM file_signouts").fetchone()[0]
                last_audit = db.execute("SELECT max(seq) FROM audit").fetchone()[0]
                durable = dict(db.execute("SELECT id, disposition FROM events"))
            trajectory, = (directory / "trajectories").glob("*/trajectory.jsonl")
            last_projected = max((row.get("audit_seq", 0) for row in map(json.loads, trajectory.read_text().splitlines())), default=0)
            assert post_stop == 0
            commits = {row["id"]: row for row in map(json.loads, (directory / "commits.jsonl").read_text().splitlines())}
            accepted = {"applied", "old_version"}
            observations, failures, revocation_metrics = [], [], None
            for reply in ordinary + [revocation]:
                row = commits.get(reply["id"])
                if reply["status"] not in accepted:
                    failure = {"id": reply["id"], "status": reply["status"],
                               "durable_row_found": reply["id"] in durable}
                    if reply is revocation:
                        revocation_metrics = failure
                    failures.append(failure)
                    continue
                assert row["status"] == durable[reply["id"]] == reply["status"]
                observed = {"id": row["id"], "status": row["status"],
                            "client_to_writer_ms": (row["started_ns"] - reply["sent_ns"]) / 1e6,
                            "client_to_commit_ms": (row["committed_ns"] - reply["sent_ns"]) / 1e6,
                            "writer_to_commit_ms": (row["committed_ns"] - row["started_ns"]) / 1e6,
                            "round_trip_ms": (reply["ack_ns"] - reply["sent_ns"]) / 1e6}
                if reply is revocation:
                    revocation_metrics = observed
                else:
                    observations.append(observed)
            assert rejection in {"revoked_or_ungranted", "revocation_unconfirmed"}
            assert status["file_workbench"]["signouts"] == []
            return {"events_per_second": rate, "ordinary_observations": len(ordinary),
                    "acknowledged": len(observations) + int(revocation["status"] in accepted),
                    "failed_or_unconfirmed": failures,
                    "superseded": sum(item["status"] == "old_version" for item in observations),
                    "timing_ms": {key: percentile([row[key] for row in observations])
                                  for key in ("client_to_writer_ms", "client_to_commit_ms", "writer_to_commit_ms", "round_trip_ms")},
                    "revocation": revocation_metrics, "rejected_intent": rejection,
                    "file_signouts": len(status["file_workbench"]["signouts"]),
                    "stop_round_trip_ms": round((stop_ack - stop_started) / 1e6, 3),
                    "file_signouts_after_stop": post_stop, "pending_projection_after_stop": last_audit - last_projected,
                    "events": observations}
        finally:
            if worker.poll() is None:
                worker.terminate()
                worker.wait(timeout=30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--projection", choices=("sync", "async"), default="sync")
    parser.add_argument("--controller", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.umask(0o077)
    if args.controller:
        measured_controller(args.controller, args.projection)
        return
    with tempfile.TemporaryDirectory(prefix="pisces-ingress-") as temp:
        directory = args.evidence.resolve() if args.evidence else Path(temp)
        if args.evidence:
            directory.mkdir(mode=0o700, parents=True)
        report = json.dumps({"protocol": "short-ingress-rates-v1", "sample_seconds": SAMPLE_SECONDS,
                             "projection": args.projection,
                             "rates": [trial(directory / f"rate-{rate}", rate, args.projection) for rate in RATES]}, indent=2) + "\n"
    if args.output:
        args.output.write_text(report)
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
