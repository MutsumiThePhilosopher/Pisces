"""Reach the same current state by three different routes in a native controller."""

import json
import subprocess
import sys
import time

from file_confirmation_replay import publish
from file_confirmations import confirmation_key
from ledger import encode
from prediction_replay import event
from runtime import PROFILE
from test_replay import instance

SUBJECT = "meeting"


def query(run):
    args = [sys.executable, PROFILE/"runtime.py", "--state", run.state, "how-known", SUBJECT]
    return json.loads(subprocess.check_output(args, timeout=8))


def condense(view):
    return dict(status=view["status"], basis=view["first_basis"],
                timed=view["first_learned_at"] is not None,
                events=[[item["kind"], item["source"], item.get("observed"), item["epoch"]]
                        for item in view["observations"]])


def experiment():
    with instance("acquisition") as run:
        run.start(replay=True, autobiography=True, file_confirmations=True)
        backing = run.state/"outside"
        backing.mkdir(mode=0o700)
        inbox = run.state/"file-confirmations"
        run.event("grant", "permission", dict(action="check", allowed=True))
        run.event("health", "up", dict(healthy=True))
        snapshots, results = [], {}

        def pending(version):
            ident = f"meeting-{version}"
            run.event("expectation", ident, dict(label="Meeting", due=int(time.time())-2), version=version)
            choice = run.candidate(action="check", expectation=ident)
            assert query(run)["observations"] == []
            return choice

        # The external reply arrives while a local check is still pending.
        first = pending(1)
        run.event("confirmation", "direct", dict(expected_version=1))
        assert run.ask("settle", candidate=first["id"])["status"] == "rejected"
        results["report_while_pending"] = condense(query(run))
        snapshots.append(run.ask("status")["condition"])

        # A real file observation is only learned by a settled check.
        second = pending(2)
        scope = dict(subject=SUBJECT, expectation="meeting-2", version=2)
        (backing/(confirmation_key(**scope)+".ready")).write_text(encode(scope))
        publish(backing, inbox, SUBJECT, "meeting-2", 2)
        assert not query(run)["observations"]
        assert run.ask("settle", candidate=second["id"])["status"] == "applied"
        results["found_by_check"] = condense(query(run))
        snapshots.append(run.ask("status")["condition"])

        # A negative observation followed by a delayed report across restart.
        third = pending(3)
        publish(backing, inbox, SUBJECT, "meeting-3", 3)
        receipt = run.ask("settle", candidate=third["id"])
        before = query(run)
        results["after_miss"] = condense(before)
        run.kill()
        run.start(replay=True, autobiography=True)
        assert query(run) == before
        report = event("confirmation", "delayed", dict(expected_version=3),
                       subject=SUBJECT, at=receipt["at"]-1, version=2)
        run.ask("event", event=report)
        after = query(run)
        assert after["observations"][0] == before["observations"][0]
        assert after["first_learned_at"] >= receipt["at"] > report["at"]
        results["report_after_restart"] = condense(after)
        snapshots.append(run.ask("status")["condition"])
        run.kill()
        run.start(replay=True, autobiography=True)
        assert query(run) == after
        results["effects"] = len(run.ask("status")["effects"])
        results["conditions"] = snapshots
        return results


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
