"""Restart after a real hard exit with one inconsistent local signout record."""
from contextlib import closing
import json
from pathlib import Path
import subprocess
import sys
import tempfile

from continuity import resume
from file_replay import CRASH_EXIT, NOW, counts
from file_workbench import FileGateway
from ledger import Ledger


def disrupt(db, fault):
    if fault in ("version", "call", "deadline", "digest"):
        field, value = {"version": ("payload.version", 7), "call": ("call_id", "other"),
                        "deadline": ("no_retry_after", NOW+31), "digest": ("digest", "other")}[fault]
        db.execute("UPDATE file_signouts SET body=json_set(body,?,?)", ("$."+field, value))
    if fault == "absent":
        db.execute("DELETE FROM audit WHERE kind='file_signed'")
    if fault == "duplicate":
        db.execute("INSERT INTO audit(kind,body) SELECT kind,body FROM audit WHERE kind='file_signed'")
    if fault == "proposal":
        db.execute("UPDATE candidates SET body=json_set(body,'$.expires',?) WHERE id IN "
                   "(SELECT candidate FROM file_signouts)", (NOW+180,))


def case(folder, point, fault):
    folder.mkdir(mode=0o700)
    script = Path(__file__).with_name("restart_clock_replay.py")
    child = subprocess.run([sys.executable, script, folder, "start", "keyed", point], timeout=15)
    if child.returncode != CRASH_EXIT:
        raise RuntimeError("fault injection did not interrupt the worker")
    path = folder/"control.sqlite3"
    ledger = Ledger(path)
    with closing(ledger.db):
        gate = FileGateway.open(ledger, folder)
        with ledger.db:
            disrupt(ledger.db, fault)
        before = counts(ledger.db, folder)
        report = resume(ledger, gate, NOW+2)
        after = counts(ledger.db, folder)
        issue, = gate.status()["signouts"]
    ledger = Ledger(path)
    with closing(ledger.db):
        resume(ledger, FileGateway.open(ledger, folder), NOW+3)
        if after != counts(ledger.db, folder):
            raise RuntimeError("unstable second recovery")
    return dict(gap=report["gap"]["coverage"], status=issue["status"], reason=issue["reason"],
                new_dispatches=after["dispatch_attempts"]-before["dispatch_attempts"],
                files=after["files"], consumed=after["receipts_consumed"])


def study():
    with tempfile.TemporaryDirectory() as root:
        cases = {name: ("after-signout", name) for name in
                 ("clean", "version", "call", "deadline", "digest", "absent", "duplicate", "proposal")}
        cases.update(written=("after-effect", "clean"), received=("after-receipt", "clean"),
                     changed_after_receipt=("after-receipt", "version"))
        return {name: case(Path(root)/name, *args) for name, args in cases.items()}


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
