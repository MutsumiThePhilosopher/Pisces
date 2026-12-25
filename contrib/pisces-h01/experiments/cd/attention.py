"""Offline PA-01, using the existing bounded H03 selector."""
import argparse
import json
from pathlib import Path
from random import Random
from statistics import mean
from time import monotonic, process_time

from pisces_h01.continuity.cognition_attention import DEBT_DUE, lane, select

from .experiment import interval
from .predictive import Simple


SEEDS = (31013, 37019, 59009)
CONTEXTS = ("article", "desktop")
FEATURES = ("counterexample", "independent_source", "repeat", "observable_check")
ARMS = ("fixed", "random", "experience_off", "experience", "swapped", "unrelated")


def history(rng, relevant):
    return [(feature, rng.random() < (.9 if feature == relevant else .2))
            for _ in range(12) for feature in FEATURES]


def card(identity, kind, priority, feature=None):
    return dict(id=identity, kind=kind, priority=priority, feature=feature,
                refs=[f"ref-{identity}"], scope=["synthetic"])


def choose(cards, prior, arm, random_scores, *, wait=None, debt=None):
    models = {feature: Simple("beta_count") for feature in FEATURES}
    for feature, verified in prior:
        models[feature].observe(verified)
    items = []
    for candidate in cards:
        score = candidate["priority"]
        feature = candidate["feature"]
        if feature is not None and arm in ("experience", "swapped", "unrelated"):
            score += .30 * (models[feature].forecast() - .5)
        elif feature is not None and arm == "random":
            score = random_scores[candidate["id"]]
        items.append(dict(candidate, priority=score))
    allowed = {c["refs"][0] for c in items if c["kind"] != "withdrawn"}
    election = select(wait or {}, items, trusted_refs=allowed, slots=1,
                      bytes_budget=4096, lane_age=debt)
    selected, = [c for group in election["broadcasts"] for c in group["cards"]]
    return dict(winner=selected["id"], decisions=election["decisions"],
                scores={c["id"]: c["priority"] for c in items}, waiting=election["waiting"],
                eligible=election["eligible"], served=election["served"])


def guards(cards, prior, scores):
    urgent = card("urgent", "observation", 1.1)
    withdrawn = card("withdrawn", "withdrawn", 1.2)
    result = choose([*cards, withdrawn, urgent], prior, "experience", scores)
    if result["winner"] != "urgent" or result["decisions"]["withdrawn"] != "ineligible":
        raise AssertionError("PA-01 priority or scope guard")
    return result


def debt_probe():
    quiet = card("quiet", "coverage_gap", .10)
    debt = {}
    age = {}
    for tick in range(DEBT_DUE + 1):
        urgent = card(f"arrival-{tick}", "observation", .8)
        result = choose([urgent, quiet], (), "fixed", {}, wait=age, debt=debt)
        if result["winner"] == quiet["id"]:
            return tick + 1
        age = result["waiting"]
        debt = {code: 0 if code in result["served"] else debt.get(code, 0) + 1
                for code in result["eligible"]}
    raise AssertionError(f"PA-01 waiting lane not served: {lane(quiet)}")


def scenarios(context):
    for seed in SEEDS:
        for number in range(8):
            world_id = f"{context}/{seed}/{number}"
            rng = Random(world_id)
            targets = rng.sample(FEATURES, 2)
            priors = [history(rng, target) for target in targets]
            noise = history(rng, None)
            kind = "coverage_gap" if context == "article" else "observation"
            cards = [card(f"{context}-{seed}-{number}-{i}", kind, rng.uniform(.46, .54), feature)
                     for i, feature in enumerate(FEATURES)]
            rng.shuffle(cards)
            random_scores = {c["id"]: rng.random() for c in cards}
            yield world_id, targets, priors, noise, cards, random_scores


def run(out):
    targets = {}
    for context in CONTEXTS:
        worlds = []
        for world_id, relevant_features, priors, noise, cards, random_scores in scenarios(context):
            by_life = []
            for life, relevant in enumerate(relevant_features):
                by_arm = {}
                for arm in ARMS:
                    prior = {"experience": priors[life], "swapped": priors[1 - life],
                             "unrelated": noise}.get(arm, ())
                    decision = choose(cards, prior, arm, random_scores)
                    chosen = next(c for c in cards if c["id"] == decision["winner"])
                    by_arm[arm] = int(chosen["feature"] == relevant)
                    out.write(json.dumps(dict(world=world_id, life=life, arm=arm, utility=by_arm[arm],
                                              decision=decision)) + "\n")
                check = guards(cards, priors[life], random_scores)
                out.write(json.dumps(dict(world=world_id, life=life, arm="urgent_withdrawal", decision=check)) + "\n")
                if by_arm["fixed"] != by_arm["experience_off"]:
                    raise AssertionError("PA-01 disabled changes the baseline")
                by_life.append(by_arm)
            worlds.append({arm: mean(life[arm] for life in by_life) for arm in ARMS})
        effects = {arm: interval([w["experience"] - w[arm] for w in worlds])
                   for arm in ("fixed", "random", "swapped", "unrelated")}
        targets[context] = dict(pairs=len(worlds), utility={arm: mean(w[arm] for w in worlds) for arm in ARMS},
                                gains=effects, urgent_and_withdrawal_checked=2 * len(worlds),
                                synthetic_primary_gate=all(g["lower"] > 0 for g in effects.values()))
    return dict(schema="pisces.cd.attention/1", seeds=SEEDS, targets=targets,
                quiet_lane_first_served_round=debt_probe(), reader="synthetic_scorer",
                ranking="pisces_h01.continuity.cognition_attention.select")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    wall, cpu = monotonic(), process_time()
    with (args.out / "decisions.jsonl").open("x") as traces:
        report = run(traces)
    report["resources"] = dict(wall_seconds=monotonic() - wall, process_cpu_seconds=process_time() - cpu,
                               provider_calls=0)
    with (args.out / "summary.json").open("x") as summary:
        json.dump(report, summary, indent=2, sort_keys=True)
        summary.write("\n")


if __name__ == "__main__":
    main()
