"""Transfer-only navigation episodes with public, previously encountered topology."""

from collections import Counter, deque
import argparse
import json
from pathlib import Path
import random

from .gym import Candidate, Episode, Event, NO_ACTION, Pair, REST, THINK, WAIT, View, certify_pair, score


TOPOLOGIES = {
    # Each topology has two distinct shortest routes to the terminal sites.
    "two_corridors": ((0, 1), (0, 2), (1, 3), (3, 5), (2, 4), (4, 6), (0, 7)),
    "long_bridge": ((0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 6), (5, 6), (3, 7), (0, 8)),
    "offset_loop": ((0, 1), (0, 2), (1, 7), (7, 3), (3, 5), (2, 4), (4, 6), (7, 8), (8, 4)),
}


def _shortest_first_hops(edges, origin, destination):
    if origin == destination:
        return frozenset()
    graph = {}
    for left, right in edges:
        graph.setdefault(left, set()).add(right)
        graph.setdefault(right, set()).add(left)
    distance = {destination: 0}
    frontier = deque([destination])
    while frontier:
        site = frontier.popleft()
        for neighbour in graph[site]:
            if neighbour not in distance:
                distance[neighbour] = distance[site] + 1
                frontier.append(neighbour)
    if origin not in distance:
        raise ValueError("unreachable diagnostic destination")
    return frozenset(Candidate("MOVE", n).id for n in graph[origin] if distance[n] + 1 == distance[origin])


def make_topology_pair(topology, seed):
    """Use isolated graphs absent from the GEN-P0-v1 training samples."""
    specification = TOPOLOGIES[topology]
    rng = random.Random(f"GEN-P0-v1-transfer/{topology}/{seed}")
    num_sites = max(max(pair) for pair in specification) + 1
    symbols = [f"z{n:06x}" for n in rng.sample(range(0x1000000), num_sites + 1)]
    origin, item = symbols[0], symbols[-1]
    edges = [(symbols[a], symbols[b]) for a, b in specification]
    rng.shuffle(edges)
    direct = {b if a == origin else a for a, b in edges if origin in (a, b)}
    candidates = [WAIT, THINK, REST, *(Candidate("MOVE", target) for target in sorted(direct))]
    rng.shuffle(candidates)
    view = View(Event("world", "seek_hidden", item, origin), tuple(candidates))
    shared = tuple(Event("world", "traversed_edge", a, b) for a, b in edges)
    endpoints = (symbols[5], symbols[6])
    reports = tuple(Event("world", "seen_at", item, site) for site in endpoints)
    episodes = [Episode(shared + reports, view, _shortest_first_hops(edges, origin, endpoints[1])),
                Episode(shared + reports[::-1], view, _shortest_first_hops(edges, origin, endpoints[0]))]
    rng.shuffle(episodes)
    result = Pair(f"F08-{topology}-{seed:06d}", "F08", 2, seed, tuple(episodes))
    certify_pair(result)
    return result


def earlier_map_rule(history, view):
    edges = [(event.subject, event.value) for event in history if event.kind == "traversed_edge"]
    destination = next(event.value for event in reversed(history)
                       if event.kind == "seen_at" and event.subject == view.observation.subject)
    # Evaluate public routes independently of the environment's breadth-first oracle.
    unreachable = len(edges) + 2
    distances = {destination: 0}
    for _ in edges:
        for a, b in edges:
            distances[a] = min(distances.get(a, unreachable), distances.get(b, unreachable) + 1)
            distances[b] = min(distances.get(b, unreachable), distances.get(a, unreachable) + 1)
    moves = [c for c in view.candidates if c.kind == "MOVE" and distances.get(c.target, unreachable) < unreachable]
    return min(moves, key=lambda opt: (distances[opt.target], opt.id)).id if moves else WAIT.id


def transfer_pilot(count=8, seed=2304):
    """Evaluate controls on new topologies without using cases for fitting."""
    grouped = {}
    for topology in TOPOLOGIES:
        totals = {name: Counter() for name in ("current_only", "fixed_first_move", "public_map_rule", "oracle")}
        for i in range(count):
            pair = make_topology_pair(topology, seed + i)
            records = {name: [] for name in totals}
            for arm in pair.episodes:
                chosen = {"current_only": WAIT.id,
                          "fixed_first_move": next(c.id for c in arm.decision.candidates if c.kind == "MOVE"),
                          "public_map_rule": earlier_map_rule(arm.history, arm.decision),
                          "oracle": min(arm.acceptable)}
                for policy, recommendation in chosen.items():
                    records[policy].append(score(arm, recommendation))
            for name, outcomes in records.items():
                totals[name].update(correct=sum(outcomes), decisions=len(outcomes),
                                    all_arms_correct=int(all(outcomes)), independent_pairs=1)
        grouped[topology] = totals
    return {"scope": "public_development_transfer_only", "cases_per_topology": count,
            "phase": "synthetic_control_pilot", "no_action_ids": sorted(NO_ACTION), "topologies": grouped}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf-8") as report:
        json.dump(transfer_pilot(), report, indent=2, allow_nan=False)
        report.write("\n")
