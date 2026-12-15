"""Change one permission while a calendar bid competes with two other bids."""
from contextlib import closing
import json
from pathlib import Path
import tempfile
import time

from attention_replay import seed
from cognition import decision_for
from prediction_replay import event
from runtime import Controller, RunOptions


def trial(mode, action, change):
    with tempfile.TemporaryDirectory() as root:
        controller = Controller(Path(root), RunOptions(model="script", attention="competition", interrupt=mode))
        db = controller.ledger
        with closing(db.db):
            now = int(time.time())
            seed(db, 10, now=now)
            for kind in ("check", "continue"):
                db.ingest(event("grant", "allow-"+kind, dict(action=kind, allowed=True), at=now))
            db.ingest(event("health", "healthy", dict(healthy=True), at=now))
            db.ingest(event("expectation", "pending", dict(label="local", due=now-120), at=now))
            if action == "continue":
                view = db.snapshot("timer", now)
                proposal = db.propose(view, dict(action="check", model="script", reason="setup"), now)
                db.settle(proposal["id"], now)
            packet = controller.handle(dict(command="snapshot", trigger="timer"))
            winning = controller.pending.snapshot["workspace"]["broadcast"][0]
            decision = decision_for(packet["snapshot"], "script")
            if decision["action"] != action:
                raise RuntimeError("unexpected winner")
            other = "continue" if action == "check" else "check"
            target = other if change == "other" else action
            if change != "control":
                update = event("grant", "revision", dict(action=target, allowed=change=="renew"),
                               version=2, at=now)
                controller.handle(dict(command="event", event=update))
            active = controller.handle(dict(command="ticket_status", ticket=packet["ticket"]))["active"]
            result = controller.handle(dict(command="propose", ticket=packet["ticket"], decision=decision))
            receipt = db.receipt(result["id"]) if "id" in result else result
            effects = [r[0] for r in db.db.execute("SELECT action FROM effects ORDER BY rowid")]
            return dict(active=active, visible=packet["snapshot"], refs=sorted(winning["refs"]),
                        status=receipt["status"], reason=receipt.get("reason"), effects=effects,
                        remaining=db.snapshot("timer", int(time.time()))["options"])


def study():
    return {f"{mode}-{action}": {change: trial(mode, action, change)
                                  for change in ("control", "other", "revoke", "renew")}
            for mode in ("early", "settlement") for action in ("check", "continue")}


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
