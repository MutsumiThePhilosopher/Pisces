"""Two real controllers, the same scripted calendar, delayed local delivery."""

from contextlib import ExitStack
import json
import time

from prediction_replay import event
from test_replay import instance

LAGS = (8, 11, None, 12, 9, None, 10)


def experiment():
    with ExitStack() as stack:
        runs = {mode: stack.enter_context(instance("delivery-" + mode)) for mode in ("coverage", "received")}
        for mode, runner in runs.items():
            runner.start(timing=mode)

        def send(kind, key, at, value, version=1):
            packet = event(kind, key, value, at=at, version=version)
            for run in runs.values():
                if run.ask("event", event=packet)["status"] != "applied":
                    raise RuntimeError(key)

        start = int(time.time())
        send("health", "online", start, {"healthy": True})
        for version, lag in enumerate(LAGS, 1):
            at = int(time.time())
            due = at + 5
            if version == len(LAGS):
                send("grant", "permission", at, {"action": "check", "allowed": True})
            send("expectation", f"appointment-{version}", at, {"label": "Scheduled reply", "due": due}, version)
            until = due + (lag if lag is not None else 47)
            time.sleep(max(0, until + .15 - time.time()))
            if lag is not None:
                send("confirmation", f"reply-{version}", due, {"expected_version": version}, version)
                time.sleep(1.1)
        time.sleep(6)
        report = dict(seconds=int(time.time()) - start, planned_lags=LAGS, comparison={})
        for mode, run in runs.items():
            snapshot = run.ask("status")
            events = [json.loads(row["content"]) for row in run.trace() if row.get("kind") == "event"
                      and row.get("source") == "pisces-ledger"]
            lags = {row["id"]: row["received_at"] - row["at"] for row in events if row["kind"] == "confirmation"}
            decisions = []
            receipts = {r["candidate"]: r for r in snapshot["receipts"]}
            for proposal in snapshot["candidates"]:
                if proposal["expectation"] != f"appointment-{len(LAGS)}":
                    continue
                receipt = receipts.get(proposal["id"])
                if receipt and receipt["at"] >= due:
                    timing = proposal["timing"]
                    decisions.append(dict(offset=receipt["at"] - due, action=proposal["action"],
                                          trigger=proposal["trigger"], status=receipt["status"],
                                          p_missing=timing["p_missing"], history=timing["support"]))
            report["comparison"][mode] = dict(lags=lags, decisions=decisions,
                                             checks=sum(e["action"] == "check" for e in snapshot["effects"]),
                                             final=snapshot["condition"])
        return report


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
