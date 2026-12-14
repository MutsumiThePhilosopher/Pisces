"""Observe two automatic Headlong wakes, then recover in a new controller."""

import json
from test_replay import instance


def experiment():
    with instance("idle-live") as run:
        run.start(idle_study=True)
        first = run.wait(lambda s: s["studies"])
        second = run.wait(lambda s: s["studies"] if len(s["studies"]) == 2 else None, timeout=90)
        assert second[1:] == first
        run.kill()
        run.start(idle_study=True)
        state = run.wait(lambda s: s if len(s["studies"]) == 3 else None)
        assert state["studies"][1:] == second
        candidates = {c["id"]: c for c in state["candidates"]}
        rows = []
        for item in reversed(state["studies"]):
            candidate = candidates[item["trigger"]]
            rows.append(dict(wake=candidate["trigger"], epoch=candidate["epoch"], at=item["at"],
                             topic=item["topic"], finding=item["finding"], replication=item.get("replication")))
        assert rows[1]["wake"] == "timer" and rows[2]["epoch"] != rows[1]["epoch"]
        assert not state["effects"]
        return rows


if __name__ == "__main__":
    print(json.dumps(experiment(), indent=2))
