"""Interrupt recovery itself and compare a normal clock with rolled-back time."""

from contextlib import closing
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from continuity import resume
from file_replay import CRASH_EXIT, NOW, counts, prepare
from file_workbench import FileGateway
from ledger import Ledger


def worker(state, stage, mode, fault):
    db = Ledger(state/"control.sqlite3")
    gate = FileGateway.open(db, state, mode)

    def stop(point):
        if point == fault:
            os._exit(CRASH_EXIT)

    gate.checkpoint = stop
    if stage == "start":
        resume(db, gate, NOW-2)
        candidate = prepare(db)
        db.settle(candidate["id"], NOW)
    else:
        resume(db, gate, NOW+1)
    raise RuntimeError("requested exit was not reached")


def schedule(state, mode, point, offset, during=None):
    state.mkdir(mode=0o700)
    for stage, fault in (("start",point), ("recover",during)):
        if fault:
            result = subprocess.run([sys.executable, __file__, state, stage, mode, fault], timeout=15)
            if result.returncode != CRASH_EXIT:
                raise RuntimeError("unexpected worker exit")
    db = Ledger(state/"control.sqlite3")
    with closing(db.db):
        gate = FileGateway.open(db, state)
        before = counts(db.db, state)
        report = resume(db, gate, NOW+offset)
        after = counts(db.db, state)
        reason = gate.status()["signouts"][0]["reason"]
    db = Ledger(state/"control.sqlite3")
    with closing(db.db):
        gate = FileGateway.open(db, state)
        resume(db, gate, NOW+9)
        if counts(db.db, state) != after:
            raise RuntimeError("another restart changed the result")
    return dict(gap=report["gap"], interrupted=report.get("interrupted_recoveries"),
                reason=reason, before=before, after=after)


def study():
    cases = {"normal":("keyed","after-signout",2),
             "reversed":("keyed","after-signout",-4),
             "witness":("keyed","after-effect",-4),
             "unverified":("query","after-signout",2),
             "retry_cut":("keyed","after-signout",2,"after-effect"),
             "receipt_cut":("query","after-effect",2,"after-receipt"),
             "consumed_cut":("keyed","after-effect",2,"after-consume")}
    with tempfile.TemporaryDirectory() as root:
        return {label:schedule(Path(root)/label,*args) for label,args in cases.items()}


if __name__ == "__main__":
    if len(sys.argv)>1:
        worker(Path(sys.argv[1]), *sys.argv[2:])
    else:
        print(json.dumps(study(), indent=2))
