"""Deliver a previously proposed check while the next model process is still active."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import duplex_replay as duplex
from prediction_replay import event
import runtime


def serve(state, mode, case):
    class Controller(runtime.Controller):
        def __init__(self, directory, options):
            super().__init__(directory, options)
            self.env.update(THINKERS_DIR=str(directory/"fixture-thinkers"),
                            PISCES_FIXTURE=str(Path(duplex.__file__).resolve()))
            now = int(time.time())
            db = self.ledger
            db.ingest(event("grant", "fallback", {"action": "continue", "allowed": True}, at=now))
            db.ingest(event("lookup", "outcome", {"expected_version": 1, "found": case != "missing"}, at=now))
            prior = db.propose(db.snapshot("timer", now),
                               dict(action="check", reason="Prior request", model="local-language"), now)
            (state/"prior").write_text(prior["id"])
            if case == "other":
                for kind, key, value in (("grant", "allow", {"action": "check", "allowed": True}),
                                         ("health", "available", {"healthy": True}),
                                         ("expectation", "urgent", {"due": now-100, "label": "Other item"})):
                    db.ingest(event(kind, key, value, subject="other", at=now))

    runtime.Controller = Controller
    runtime.serve(state, runtime.RunOptions(model="local-language", interrupt=mode, replay=True))


def trial(state, mode, case):
    duplex.prepare(state)
    with (state/"launcher.log").open("w") as log:
        proc = subprocess.Popen([sys.executable, __file__, str(state), mode, case], stdout=log, stderr=log)
        try:
            def ask(cmd, **fields):
                return runtime.request(state/"control.sock", dict(command=cmd, **fields))

            def read(name):
                return json.loads((state/f"first-model-{name}.json").read_text())

            start = duplex.wait_for(proc, lambda: read("start"))["start"]
            prior = (state/"prior").read_text()
            injected = time.monotonic()
            receipt = ask("settle", candidate=prior)
            ack = time.monotonic()
            assert receipt["status"] == "applied"
            assert ask("settle", candidate=prior) == receipt
            finish = duplex.wait_for(proc, lambda: read("finish"))

            def next_choice():
                later = [c for c in ask("status")["candidates"] if c["id"] != prior]
                return later[0] if later else None

            choice = duplex.wait_for(proc, next_choice)
            chosen = time.monotonic()
            result = ask("settle", candidate=choice["id"])
            view = ask("status")
            return dict(worker=finish["result"], received=receipt["observed"],
                        before_exit=ack < finish["finish"], next_action=choice["action"],
                        target=choice["expectation"], status=result.get("reason", result["status"]),
                        next_proposal_ms=round(1000*(chosen-injected), 2),
                        worker_ms=round(1000*(finish["finish"]-start), 2),
                        after_injection_ms=round(1000*(finish["finish"]-injected), 2),
                        effects=[[e["expectation"], e["action"]] for e in view["effects"]])
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=30)


def study():
    with tempfile.TemporaryDirectory(prefix="receipt-duplex-") as root:
        return {mode+"-"+case: trial(Path(root)/(mode+case), mode, case)
                for mode in ("settlement", "early") for case in ("found", "missing", "other")}


if __name__ == "__main__":
    os.umask(0o077)
    if len(sys.argv) > 1:
        serve(Path(sys.argv[1]), *sys.argv[2:])
    else:
        print(json.dumps(study(), indent=2))
