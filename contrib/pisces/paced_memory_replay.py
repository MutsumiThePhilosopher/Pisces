"""Hold the six completed checks constant while changing the competing sources."""
from contextlib import closing, nullcontext
import json
from unittest.mock import patch

from attention import decision_view
from cognition import decision_for
from ledger import Ledger
from prediction_replay import NOW, event
from test_forecast_inquiry import append_checks

TICKS = (0, 59, 60, 61, 62, 63, 120, 121, 122, 123)


def trial(mode, *, load=10, journal=True, urgent=False, mask=False):
    db = Ledger(":memory:")
    with closing(db.db), patch("time.time", return_value=NOW):
        append_checks(db, 1, [1]*6)
        db.attention, db.idle_choice = mode, True
        if journal:
            for name in ("east", "west"):
                db.ingest(event("note", name, dict(text="independent"), subject=name))
        trace = []
        seen = set()
        for i, tick in enumerate(TICKS):
            now = NOW+tick
            if tick in (0,120):
                db.ingest(event("resource", f"cpu-{tick}", dict(cpu_busy_pct=load),
                                version=i+1, subject="local-host", at=now))
            if urgent and tick == 63:
                db.ingest(event("expectation", "urgent", dict(label="new", due=now),
                                subject="source", version=7, at=now))
                db.ingest(event("lookup", "answer", dict(expected_version=7, found=True),
                                subject="source", version=7, at=now))
            with patch.object(db, "recent_units", return_value=0) if mask else nullcontext():
                view = db.snapshot("timer", now)
                public = decision_view(view)
                choice = db.propose(view, decision_for(public, "script"), now)
                receipt = db.settle(choice["id"], now)
            refs = choice.get("recollection", {}).get("refs", [])
            if seen.intersection(refs) or receipt["status"] != "applied":
                raise RuntimeError("repeated episode or rejected proposal")
            seen.update(refs)
            trace.append(dict(t=tick, action=receipt["action"], source=choice["workspace"]["consumed"]["source"],
                              bids=[b["source"] for b in view["workspace"]["bids"]],
                              slots=len(public["workspace"]["broadcast"]), units=db.recent_units(now),
                              notes=len(receipt["memory_refs"]), episodes=len(refs)))
        return dict(trace=trace, distinct=len(seen), effects=len(db.status()["effects"]))


def study():
    return dict(combined=trial("paced-memory"), no_memory=trial("paced"),
                masked=trial("paced-memory", mask=True),
                no_notes=trial("paced-memory", journal=False), busy=trial("paced-memory", load=70),
                urgent=trial("paced-memory", urgent=True), unpaced=trial("idle-memory", journal=False))


if __name__ == "__main__":
    print(json.dumps(study(), separators=(",",":")))
