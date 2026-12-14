"""Interrupt a controlled slow model step under native Headlong dispatch."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from cancellable import DeliberationCancelled, completion
import cognition
from ledger import Ledger
from prediction_replay import event
import runtime

WORK_SECONDS = 2.5


def fixture_model(snapshot, _broadcasts, active=None):
    state = Path(os.environ["IDENTITY_DIR"])
    start = state / "first-model-start.json"
    action = "check" if "check" in snapshot["options"] else "rest"
    if start.exists():
        return "continue" if "continue" in snapshot["options"] else action
    start.write_text(json.dumps({"start": time.monotonic()}))
    result = "completed"
    try:
        program = "import sys, time; time.sleep(float(sys.argv[1]))"
        completion([sys.executable, "-c", program, str(WORK_SECONDS)], env={}, cwd=state,
                   active=active if active else lambda: True)
    except DeliberationCancelled:
        result = "cancelled"
        raise
    finally:
        (state / "first-model-finish.json").write_text(json.dumps({"finish": time.monotonic(), "result": result}))
    return action


def fixture_controller(state, mode):
    original = runtime.Controller

    class FixtureController(original):
        def __init__(self, directory, options):
            super().__init__(directory, options)
            self.env.update(THINKERS_DIR=str(directory / "fixture-thinkers"), PISCES_FIXTURE=str(Path(__file__).resolve()))

    runtime.Controller = FixtureController
    runtime.serve(state, runtime.RunOptions(model="local-language", interrupt=mode))


def wait_for(process, read):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"fixture controller exited with {process.returncode}")
        try:
            result = read()
        except (FileNotFoundError, ConnectionRefusedError, json.JSONDecodeError):
            result = None
        if result is not None:
            return result
        time.sleep(.03)
    raise RuntimeError("duplex fixture timed out")


def prepare(state):
    state.mkdir(mode=0o700)
    selected = state / "fixture-thinkers" / "pisces"
    selected.mkdir(parents=True)
    subscriptions = runtime.PROFILE / "thinkers" / "pisces" / "subscriptions.jsonl"
    (selected / "subscriptions.jsonl").write_bytes(subscriptions.read_bytes())
    step = selected / "step"
    step.write_text('#!/bin/sh\nexec "$PISCES_PYTHON" "$PISCES_FIXTURE" --worker\n')
    step.chmod(0o700)
    now = int(time.time())
    ledger = Ledger(state / "control.sqlite3")
    try:
        ledger.ingest(event("grant", "allowed", {"action": "check", "allowed": True}, at=now))
        ledger.ingest(event("health", "healthy", {"healthy": True}, at=now))
        ledger.ingest(event("expectation", "old", {"label": "Pending confirmation", "due": now - 10}, at=now))
    finally:
        ledger.db.close()


def trial(state, mode, related):
    prepare(state)
    control = state / "control.sock"
    now = int(time.time())
    revision = (event("expectation", "revision", {"label": "Rescheduled", "due": now + 600}, version=2, at=now)
                if related else event("health", "unrelated", {"healthy": False}, subject="other-subject", at=now))
    with (state / "launcher.log").open("w") as log:
        process = subprocess.Popen([sys.executable, __file__, "--controller", str(state), mode], stdout=log, stderr=log)
        try:
            start = wait_for(process, lambda: json.loads((state / "first-model-start.json").read_text()))["start"]
            injected = time.monotonic()
            assert runtime.request(control, {"command": "event", "event": revision})["status"] == "applied"
            acknowledged = time.monotonic()
            finish = wait_for(process, lambda: json.loads((state / "first-model-finish.json").read_text()))
            trace, = (state / "trajectories").glob("*/trajectory.jsonl")

            def outcome():
                rows = [json.loads(line) for line in trace.read_text().splitlines()]
                if related and mode == "early":
                    cancelled = any(row.get("kind") == "deliberation_cancelled" for row in rows)
                    return {"cancelled": True} if cancelled else None
                state_view = runtime.request(control, {"command": "status"})
                old = [c for c in state_view["candidates"] if c["expectation"] == "old"]
                receipt = next((r for r in state_view["receipts"] if old and r["candidate"] == old[0]["id"]), None)
                return {"receipt": receipt} if receipt else None

            evidence = wait_for(process, outcome)
            state_view = runtime.request(control, {"command": "status"})
            effects = state_view["effects"]
            return {"mode": mode, "related": related, "worker_result": finish["result"],
                    "worker_ms": round(1000 * (finish["finish"] - start), 1),
                    "incoming_ms": round(1000 * (acknowledged - injected), 1),
                    "incoming_before_worker_exit": acknowledged < finish["finish"],
                    "old_candidates": sum(c["expectation"] == "old" for c in state_view["candidates"]),
                    "effects": [{"expectation": effect["expectation"], "action": effect["action"]} for effect in effects],
                    **evidence}
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=30)


def experiment(directory):
    return {"protocol": "native-duplex-interruption-v1", "worker_seconds": WORK_SECONDS,
            "arms": {name: trial(directory / name, mode, related) for name, mode, related in (
                ("settlement-related", "settlement", True),
                ("early-related", "early", True),
                ("early-unrelated", "early", False),
            )}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--controller", nargs=2, metavar=("PATH", "MODE"), help=argparse.SUPPRESS)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.umask(0o077)
    if args.controller:
        fixture_controller(Path(args.controller[0]), args.controller[1])
        return
    if args.worker:
        cognition.local_model = fixture_model
        cognition.main()
        return
    with tempfile.TemporaryDirectory(prefix="pisces-duplex-") as temp:
        directory = args.evidence.resolve() if args.evidence else Path(temp)
        if args.evidence:
            directory.mkdir(mode=0o700, parents=True)
        result = json.dumps(experiment(directory), indent=2) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
