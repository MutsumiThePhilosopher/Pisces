"""Give an older appointment its last missing prerequisite during a slow decision."""
from contextlib import closing
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import duplex_replay as duplex
from ledger import Ledger
from prediction_replay import event
from runtime import request


def trial(state, mode, age, allowed):
    duplex.prepare(state)
    db = Ledger(state/"control.sqlite3")
    now = int(time.time())
    with closing(db.db):
        db.ingest(event("expectation", "peer", dict(label="peer", due=now-age), subject="peer", at=now))
        db.ingest(event("health", "online", dict(healthy=True), subject="peer", at=now))
    control = state/"control.sock"
    with (state/"launcher.log").open("w") as log:
        proc = subprocess.Popen([sys.executable, duplex.__file__, "--controller", str(state), mode],
                                stdout=log, stderr=log)
        try:
            duplex.wait_for(proc, lambda: json.loads((state/"first-model-start.json").read_text()))
            start = time.monotonic()
            grant = event("grant", "peer-rule", dict(action="check", allowed=allowed), subject="peer", at=now)
            assert request(control, dict(command="event", event=grant))["status"] == "applied"
            received = time.monotonic()
            finish = duplex.wait_for(proc, lambda: json.loads((state/"first-model-finish.json").read_text()))
            def effects():
                rows = request(control, dict(command="status"))["effects"]
                return rows or None
            rows = duplex.wait_for(proc, effects)
            return dict(worker=finish["result"], first=rows[0]["expectation"],
                        before_exit=received < finish["finish"],
                        first_observed_ms=round(1000*(time.monotonic()-start), 1))
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=30)


def study():
    with tempfile.TemporaryDirectory() as root:
        return {name: trial(Path(root)/name, mode, age, allowed)
                for name, mode, age, allowed in (("baseline", "settlement", 100, True),
                                                 ("urgent", "early", 100, True),
                                                 ("later", "early", 1, True),
                                                 ("denied", "early", 100, False))}


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
