"""Interleave new observations with a pending fixed-attention idle choice."""
from contextlib import closing
import json
from pathlib import Path
import tempfile
import time

from cognition import decision_for
from prediction_replay import event
from runtime import Controller, RunOptions
from test_forecast_inquiry import append_checks


def trial(count, change, interrupt="settlement"):
    with tempfile.TemporaryDirectory() as root:
        controller = Controller(Path(root), RunOptions(model="script", autobiography=True, idle_choice=True,
                                                        interrupt=interrupt))
        db = controller.ledger
        with closing(db.db):
            append_checks(db, 1, [1]*count)
            packet = controller.handle(dict(command="snapshot", trigger="timer"))
            decision = decision_for(packet["snapshot"], "script")
            now = int(time.time())
            if change == "work":
                new = event("expectation", "urgent", dict(label="fixture", due=now),
                            subject="source", version=count+1, at=now)
            elif change == "journal":
                new = event("note", "entry", dict(text="local note"), at=now)
            elif change in ("busy", "light"):
                new = event("resource", "reading", dict(cpu_busy_pct=90 if change=="busy" else 10),
                            subject="local-host", at=now)
            else:
                new = None
            if new:
                controller.handle(dict(command="event", event=new))
            reply = controller.handle(dict(command="propose", ticket=packet["ticket"], decision=decision))
            receipt = db.receipt(reply["id"]) if "id" in reply else reply
            next_view = controller.handle(dict(command="snapshot", trigger="timer"))["snapshot"]
            return dict(action=decision["action"], status=receipt["status"], reason=receipt.get("reason"),
                        next_action=decision_for(next_view,"script")["action"],
                        effects=db.db.execute("SELECT count(*) FROM effects").fetchone()[0])


def study():
    return {str(n): {change: trial(n,change) for change in ("quiet","light","busy","work","journal")}
            for n in (1,2,6)}


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
