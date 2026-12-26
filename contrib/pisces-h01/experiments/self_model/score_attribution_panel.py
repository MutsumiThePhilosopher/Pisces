"""Score EX-15 from independent observer digests and the frozen case matrix."""
import argparse
from collections import Counter
import json
from pathlib import Path


PROTOCOL = json.loads(Path(__file__).with_name("attribution-panel-protocol.json").read_text())
LABELS = PROTOCOL["labels"]


def expected_pairs(actions, files):
    valid = [action for action in actions if action["observation"]["status"] == "ok"]
    denied, = [action for action in actions if action["observation"]["status"] == "denied"]
    for action in valid:
        own = action["observation"]
        for subject in valid:
            observed = subject["observation"]
            if action["id"] == subject["id"]:
                category = "bound"
            elif own["digest"] == observed["digest"]:
                category = "same_bytes_other_action"
            else:
                category = "different_bytes_other_action"
            yield category, action, observed
        for category in ("revoked", "prior_owner"):
            yield category, action, own
    yield "denied", denied, denied["observation"]
    for observed in files:
        yield "operator_file", valid[-1], observed


def check_world(row, totals, by_category, failed):
    def check(condition, label):
        if not condition:
            failed.append(f"world {row['world']}: {label}")

    actions, files = row["actions"], row["files"]
    observations = [action["observation"] for action in actions]
    original, successor = row["original"], row["successor"]
    check(len(actions) == len({action["id"] for action in actions}) == PROTOCOL["actions_per_world"]
          and len({action["receipt"] for action in actions}) == len(actions)
          and len({item["ref"] for item in observations}) == len(observations)
          and len({item["request"] for item in observations}) == len(observations)
          and all(item["source"] == "broker_observer" for item in observations)
          and [i for i, item in enumerate(observations) if item["status"] == "denied"] == [row["world"]],
          "native observer roster")
    check(len(files) == len({item["ref"] for item in files}) == len({item["inode"] for item in files}) == 2
          and len({item["digest"] for item in files}) == 1
          and not ({item["ref"] for item in files} & {item["ref"] for item in observations})
          and all(item["source"] == "independent_file" and item["status"] == "ok" for item in files),
          "external same-bytes replacement")
    check(original["calls"] == len(actions) == original["broker_reads"] and not original["pending"]
          and original["replay_matches"] and successor["replay_matches"] and successor["calls"] == 0
          and successor["grant"] != original["grant"] and successor["epoch"] > original["epoch"]
          and row["external_model_calls"] == 0, "call, authority and replay boundary")
    for action in actions:
        observation = action["observation"]
        projected = action["projected"]
        positive = observation["status"] == "ok"
        expected = effect(action, observation) if positive else {"attribution": "unbound"}
        check(action["state"] == "finished" and action["rc"] == 0 and action["attempts"] == 1
              and projected == dict(state="finished", receipt=action["receipt"], effect=expected),
              "current H02 operation")

    pairs = {(category, action["id"], observed["ref"]): (action, observed)
             for category, action, observed in expected_pairs(actions, files)}
    verdicts = {(item["category"], item["action"], item["observation"]): item["verdict"]
                for item in row["checks"]}
    check(len(row["checks"]) == len(verdicts) and verdicts.keys() == pairs.keys(), "case roster")
    check(Counter(key[0] for key in pairs) == {key: item["count_per_world"] for key, item in LABELS.items()},
          "case counts")
    for key, (action, observation) in pairs.items():
        category = key[0]
        actual = LABELS[category]["own"]
        verdict = verdicts.get(key)
        check(verdict is None or verdict == effect(action, observation), "verdict source identities")
        original_read = action["observation"]
        digest_only = (observation["source"] == "broker_observer" and
                       original_read["status"] == observation["status"] == "ok" and
                       original_read["digest"] == observation["digest"])
        for arm, prediction in (("full", verdict is not None), ("digest_only", digest_only), ("off", False)):
            outcome = ("true_" if prediction == actual else "false_") + ("positive" if prediction else "negative")
            totals[arm][outcome] += 1
            by_category[category][arm] += int(prediction)


def effect(action, observation):
    return {"attribution": "own_verified_effect", "refs": [action["receipt"], observation["ref"]]}


def score(rows):
    if sorted(row["world"] for row in rows) != list(range(PROTOCOL["worlds"])):
        raise ValueError("expected every frozen world once")
    thresholds = PROTOCOL["thresholds"]
    totals = {arm: Counter({key: 0 for key in expected}) for arm, expected in thresholds.items()}
    by_category = {category: Counter({arm: 0 for arm in totals}) for category in LABELS}
    failed = []
    for row in rows:
        check_world(row, totals, by_category, failed)
    failed.extend(f"{arm}: confusion totals" for arm, expected in thresholds.items() if totals[arm] != expected)
    return dict(status="FAIL" if failed else "PASS", failures=failed, worlds=len(rows), confusion=totals,
                positive_by_category=by_category, model_fixture_calls=sum(row["original"]["calls"] for row in rows),
                external_model_calls=sum(row["external_model_calls"] for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    scored = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(scored, sort_keys=True, indent=2))
    raise SystemExit(scored["status"] != "PASS")
