"""A private CLI correction, fresh read, conflicting edit and explicit withdrawal."""
import json
import subprocess
import sys

from ledger import Ledger
from prediction_replay import event, NOW
from runtime import PROFILE
from test_replay import instance


def midway(replacement):
    ledger = Ledger(":memory:")
    try:
        ledger.ingest(event("note", "revision-1", {"text": "周三见"}))
        view = ledger.snapshot("inbox", NOW)
        decision = dict(action="reflect", reason="read current note", model="script")
        candidate = ledger.propose(view, decision, NOW)
        ledger.ingest(event("note", "revision-2", replacement, version=2))
        previous = ledger.settle(candidate["id"], NOW)
        current = ledger.snapshot("timer", NOW)
        return dict(current=[n["id"] for n in current["notes"]],
                    prior_status=previous["status"], prior_reason=previous.get("reason"))
    finally:
        ledger.db.close()


def replay():
    with instance("journal") as run:
        run.start()
        def call(*args, text=None, succeeds=True):
            result = subprocess.run([sys.executable, PROFILE/"runtime.py", "--state", run.state, *args],
                                    input=text, text=True, capture_output=True, timeout=15)
            if not succeeds and result.returncode == 1 and "version changed" in result.stderr:
                return "held"
            if result.returncode or not succeeds:
                raise RuntimeError("unexpected journal command result")
            return json.loads(result.stdout)

        empty = call("journal", "meeting")
        initial = call("remember", "meeting", "--after", "0", text="周三见\n")
        call("remember", "another", "--after", "0", text="周四见")
        change = call("remember", "meeting", "--after", "1", text="改到周五见")
        stale = call("remember", "meeting", "--after", "1", text="周三不变", succeeds=False)
        run.kill()
        run.start()
        current = call("journal", "meeting")
        used = run.wait(lambda state: next((r for r in state["receipts"]
                                          if r["status"] == "applied" and r["epoch"] == state["epoch"]
                                          and change["id"] in r.get("memory_refs", ())), None))
        removed = call("withdraw-note", "meeting", "--after", "2")
        run.kill()
        status = run.start()
        withdrawn = call("journal", "meeting")
        other = call("journal", "another")
        trace = json.dumps(run.trace(), ensure_ascii=False)
        return dict(versions=[row["version"] for row in (empty, initial, change, removed)],
                    stale=stale, recalled=current.get("text"), source=current["source"],
                    used_corrected=change["id"] in used["memory_refs"],
                    used_original=initial["id"] in used["memory_refs"],
                    withdrawn=withdrawn["status"], text_after="text" in withdrawn,
                    remaining=[n["text"] for n in status["notes"]], other=other["text"],
                    journal_text_projected=any(s in trace for s in ("周三", "周四", "周五")),
                    simulated_effects=len(status["effects"]))


if __name__ == "__main__":
    print(json.dumps(dict(correction=midway({"text": "改到周五见"}),
                          withdrawal=midway({"text": "", "withdrawn": True}),
                          cli=replay()), ensure_ascii=False, indent=2))
