"""Check NI-2 probe budgets, same-evidence arms and point estimates from raw receipts."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import gzip
import json
import math
from pathlib import Path


ENGINES = ("minigrid", "frozenlake")
PROJECTIONS = {"117", "223", "347"}
SAME_EVIDENCE = {"same_frozen", "same_shuffle", "same_swap", "same_zero", "literal_same"}
FOUR_PROBE = {"value", "fixed", "entropy", "literal", "selector_swap", "selector_zero"} | SAME_EVIDENCE


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def geometry(row):
    return row["family"], row["holes"], row["index"]


def audit(root):
    verified = json.loads((root / "verified.json").read_text())
    metrics = defaultdict(Counter)
    worlds = set()
    actions = episodes = charges = same = 0
    for forecast, world in zip(rows(root / "forecasts.jsonl.gz"), rows(root / "worlds.jsonl.gz"), strict=True):
        family, holes, index = geometry(forecast)
        require((family, holes, index) == geometry(world) and geometry(world) not in worlds,
                "unpaired or repeated world")
        worlds.add(geometry(world))
        for side, (view, native) in enumerate(zip(forecast["sides"], world["results"], strict=True)):
            cell = f"{ENGINES[family]}/{holes}/{side}"
            require(len(view["initial"]) == 2, "common diagnostic budget differs")
            require(set(view["routes"]) == set(native["runs"]) == PROJECTIONS, "incomplete projections")
            tours = native["tours"]
            used = set()
            for projection, arms in view["routes"].items():
                require(set(arms) == set(native["runs"][projection]) == FOUR_PROBE | {"baseline"},
                        "missing frozen comparison")
                for arm, planned in arms.items():
                    probes = planned["probes"]
                    charge = len(view["initial"]) + len(probes)
                    require(charge == (2 if arm == "baseline" else 4), "probe budget changed")
                    if arm in SAME_EVIDENCE:
                        require(probes == arms["value"]["probes"], "matched evidence changed")
                        same += 1
                    choice = native["runs"][projection][arm]
                    require(type(choice) is int and 0 <= choice < len(tours), "movement receipt missing")
                    used.add(choice)
                    tour = tours[choice]
                    frames = tour["frames"]
                    require(tour["policy"] == planned["policy"] and 1 <= len(frames) <= 10,
                            "movement receipt disagrees with policy or cap")
                    reward = frames[-1][2]
                    require(reward in (0, 1), "unexpected reward")
                    moves = len(frames) if reward else 10
                    total = metrics[cell, arm]
                    total.update(n=1, arrival=reward, moves=moves, total_cost=moves + charge, charge=charge)
                    charges += charge
            require(used == set(range(len(tours))), "unaccounted movement receipt")
            episodes += len(tours)
            actions += sum(len(tour["frames"]) for tour in tours)
    expected_worlds = {(engine, holes, index) for engine in range(2) for holes in (5, 6) for index in range(104)}
    require(worlds == expected_worlds, "incomplete frozen world grid")
    for (cell, arm), total in metrics.items():
        require(total["n"] == 104 * len(PROJECTIONS), "incorrect point estimate denominator")
        for statistic in ("arrival", "moves", "total_cost", "charge"):
            measured = Fraction(total[statistic], total["n"])
            reported = verified["cells"][cell]["point"][statistic][arm]
            require(math.isclose(float(measured), reported, rel_tol=0, abs_tol=1e-12),
                    f"point estimate differs in {cell}, {arm}, {statistic}")
    require((len(worlds), actions, episodes, charges) ==
            (verified["world_pairs"], verified["native_actions"], verified["native_episodes"],
             verified["logical_probe_cost"]), "resource tallies differ")
    return dict(world_pairs=len(worlds), native_actions=actions, native_episodes=episodes,
                logical_probe_charges=charges, matched_evidence_comparisons=same,
                point_estimates_checked=4 * len(metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.result), indent=2, sort_keys=True))
