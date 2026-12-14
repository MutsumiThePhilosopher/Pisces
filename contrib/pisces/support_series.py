"""Replay identical schedule changes with and without persistent observations."""

from contextlib import closing
import json
from pathlib import Path
import tempfile

from initiative_replay import sandbox_worker
from support_feedback import Feedback
from support_replay import Desk, SEEDS, WORKER, sample, summarize


def visit(path, packet, truth, arm):
    feedback = Feedback(path)
    with closing(feedback.db):
        past = feedback.history(packet, limit=64)
        initial = [row for row in packet["history"] if row["subject"] == packet["subject"]
                   and row["verified"] and row["kind"] == "observed_move"]
        history = {"frozen": initial, "cumulative": initial + past,
                   "recent": (initial + past)[-2:]}[arm]
        desk = Desk(packet, truth)

        def receive(request):
            reply = desk.receive(request)
            if request["step"] == "verify":
                feedback.observe(request["proposal"], reply)
            return reply

        result = sandbox_worker(packet | dict(strategy="selective", history=history), WORKER, receive)
        return dict(result=result, offered=desk.delivered, agenda_changed=desk.effect is not None,
                    actual_goal_delta=desk.focus_minutes-30, observations_before=len(past))


def series(seed, scenarios, arm):
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for i, scenario in enumerate(scenarios):
            packet, truth = sample(seed, 1, scenario)
            packet["item"]["id"] = f"event-{i}"
            rows.append(visit(Path(tmp)/"feedback.db", packet, truth, arm))
    return rows


def experiment():
    report = {}
    for name, sequence in {
        "persistent": ["helpful"] + ["goal_changed"]*5,
        "transient": ["helpful", "goal_changed"] + ["helpful"]*4,
        "unverified": ["phantom_ack", "wrong_evidence", "outcome_missing", "lost_ack"],
    }.items():
        report[name] = {}
        for arm in ("frozen", "cumulative", "recent"):
            runs = [series(seed, sequence, arm) for seed in SEEDS]
            summary = summarize([row for run in runs for row in run])
            trace = [dict(status=r["result"]["status"], forecast=r["result"]["expected_goal_delta"],
                          observed=r["result"]["observed_goal_delta"], actual=r["actual_goal_delta"],
                          history=r["observations_before"]) for r in runs[0]]
            report[name][arm] = dict(summary=summary, first_seed=trace)
    return report


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
