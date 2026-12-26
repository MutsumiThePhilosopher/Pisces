"""Independent evaluator for the frozen engineering panel."""
import argparse
from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).parent
KIND = "common_care_concern"


def status(row, measurement, key, expected):
    if measurement == "state":
        item = row["knowledge"].get(key, {})
        return [item.get("category"), item.get("value")]
    if measurement == "history":
        return [any(item["value"] == expected[0] for item in row["history"].get(key, ()))]
    if measurement == "conflict":
        return [key in row["conflicts"]]
    if measurement == "outranks":
        concerns = row["concerns"]
        return [concerns.get(key, {}).get("priority", 0) >
                concerns.get(expected[0], {}).get("priority", 0)]
    if measurement == "count":
        return [sum(c["state"] == key for c in row["concerns"].values())]
    concern = row["concerns"].get(key, {})
    if measurement == "unknown":
        return [bool(concern.get("unknown"))]
    return [concern.get({"concern": "state", "expectation": "expectation"}[measurement])]


def evaluate(rows, worlds, checks):
    ordered = {w["id"]: [step["hour"] for step in w["steps"]] for w in worlds}
    by_key = {(r["arm"], r["world"], r["hour"]): r for r in rows}
    if len(rows) != len(by_key):
        raise ValueError("duplicate arm/world/time")
    results = {}
    for arm in sorted({r["arm"] for r in rows}):
        failures, scores = [], Counter()
        for world, planned in checks.items():
            for index, measurement, key, *expected in planned:
                hour = ordered[world][index]
                row = by_key.get((arm, world, hour))
                if row is None:
                    actual = ["missing"]
                else:
                    actual = status(row, measurement, key, expected)
                target = [True] if measurement in ("history", "outranks") else expected
                if actual == target:
                    scores["passed"] += 1
                else:
                    failures.append(dict(world=world, hour=hour, check=measurement, key=key,
                                         expected=target, observed=actual))
        arm_rows = [r for r in rows if r["arm"] == arm]
        wrong = []
        broadcasts = 0
        for row in arm_rows:
            for candidate in row["elected"]:
                if candidate["kind"] != KIND:
                    continue
                broadcasts += 1
                topics = set(s.split("/")[0] for s in candidate["sources"] if s)
                if any(row["concerns"].get(t, {}).get("state") in
                       ("resolved", "paused", "held", "withdrawn") for t in topics):
                    wrong.append(dict(world=row["world"], hour=row["hour"], candidate=candidate))
        results[arm] = dict(state_passed=scores["passed"], state_total=scores["passed"]+len(failures),
                            broadcasts=broadcasts, wrong_broadcasts=wrong, state_failures=failures,
                            action_rows=sum(r["actions"] for r in arm_rows),
                            static_due_checkpoints=sum(len(r["reminder_due"]) for r in arm_rows))
    return results


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("trace", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    rows = [json.loads(line) for line in args.trace.read_text().splitlines()]
    worlds = json.loads((ROOT/"worlds.json").read_text())["confirmation"]
    checks = json.loads((ROOT/"checks.json").read_text())
    args.output.write_text(json.dumps(evaluate(rows, worlds, checks), ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
