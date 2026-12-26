"""Recheck physical reads and weighted joint capacity using raw settlement rows."""
from collections import Counter, defaultdict
import json
from math import isclose
from pathlib import Path
import sys

import numpy as np

from independent_costs import loads, rows, total

AXES = ("foreground_bytes", "foreground_reads", "combined_bytes", "combined_reads",
        "packed_bytes", "descriptor_bytes", "accounted_bytes")
ZEROS = ("zero-guard", "zero-bytes", "zero-count", "zero-scalar", "zero-priced")


def physical_metrics(row, quantum, descriptor, capacity):
    world, schedule, plan = row["job"]
    result = row["result"]
    prewarm = result["prewarm"]
    children = result["children"]
    assert result["format"] == "packed" and result["native_network_blocked"] and not result["preloaded"]
    assert len(children) == len(schedule) == result["isolated_children"] == 3
    assert [item[0] for item in prewarm] == plan
    packed = sum(item[3] for item in prewarm)
    charge = sum(((item[3] + descriptor + quantum - 1) // quantum) * quantum for item in prewarm)
    assert charge == result["allocated"] <= capacity and packed == result["resident_bytes"]
    cached = set(plan)
    answers, logical, fore = [], [], []
    for child in children:
        answers.append(child["answer"])
        seen = []
        for name, size, digest, hit in child["events"]:
            assert hit == int(name in cached)
            event = (name, size, digest)
            seen.append(event)
            if not hit:
                fore.append(event)
        assert len(seen) == len(set(item[0] for item in seen))
        logical.append(seen)
    return [world, schedule], answers, logical, (*total(fore), *total([*fore, *prewarm]),
                                                packed, len(prewarm) * descriptor, charge)


def packed_max(weights, scores, capacity):
    best = np.zeros(capacity + 1, dtype=np.int64)
    for weight, score in zip(weights, scores, strict=True):
        if not score or weight > capacity:
            continue
        best[weight:] = np.maximum(best[weight:], best[:-weight] + score)
    return int(best[-1])


def audit(output):
    freeze = loads(output / "freeze.json")
    options = freeze["cfg"]
    quantum, descriptor, capacity = (options[name] for name in ("capacity_quantum", "index_bytes", "payload_budget"))
    assert (quantum, descriptor, capacity) == (32, 8, 32768)
    catalog = loads(output / "catalog.json")
    official = loads(output / "verified.json")
    reference = loads(output / "joint-capacity.json")
    locked = loads(output / "links.json")
    physical = {}
    for row in rows(output / "executions.jsonl.gz"):
        key = row["key"]
        assert key not in physical
        physical[key] = physical_metrics(row, quantum, descriptor, capacity)
    linked = {key for _, _, _, variants in locked for key in variants.values()}
    assert linked == set(physical) and len(physical) == official["native_waves"] == 739
    assert len(locked) == official["logical_windows"] == 120
    assert 3 * len(physical) == official["actual_subprocess_chains"] == 2217
    assert sum(1 for _ in rows(output / "forecasts.jsonl.gz")) == official["n_closed"] == 12

    grouped = defaultdict(list)
    for world, seed, offset, variants in locked:
        baseline = physical[variants["empty"]]
        assert all(physical[key][:3] == baseline[:3] for key in variants.values())
        assert baseline[-1][4:] == (0, 0, 0)
        grouped[world].append(variants)
    result = {}
    for world, variants in grouped.items():
        catalog_entries = catalog[world]
        multiplicity = Counter(arms["empty"] for arms in variants)
        assert len(variants) == 60 and len(multiplicity) == 20
        weights = [(entry["packed_size"] + descriptor + quantum - 1) // quantum for entry in catalog_entries]
        raw_count_per_entry = {}
        for key in multiplicity:
            counts = Counter(event[0] for child in physical[key][2] for event in child)
            raw_count_per_entry[key] = np.array([counts[entry["path"]] for entry in catalog_entries], dtype=np.int64)
        sizes = np.array([entry["size"] for entry in catalog_entries], dtype=np.int64)

        totals = {}
        for name, expected in official["panels"][world]["mean"].items():
            values = [physical[arms[name]][-1] for arms in variants]
            sums = [sum(row[i] for row in values) for i in range(len(AXES))]
            assert all(isclose(total_ / len(variants), expected[axis], abs_tol=1e-9)
                       for axis, total_ in zip(AXES, sums, strict=True))
            totals[name] = sums

        bytes_, reads = totals["empty"][:2]
        zero_bytes = min(totals[arm][0] for arm in ZEROS)
        zero_reads = min(totals[arm][1] for arm in ZEROS)
        denominator = 40 * bytes_ * reads
        sweep = []
        for j in range(41):
            gains = j * reads * sizes + (40 - j) * bytes_
            saved = sum(n * packed_max(weights, raw_count_per_entry[key] * gains, capacity // quantum)
                        for key, n in multiplicity.items())
            already_saved = j * reads * (bytes_ - zero_bytes) + (40 - j) * bytes_ * (reads - zero_reads)
            ceiling = (saved - already_saved) / denominator
            expected = reference[world]["sweep"][j]
            assert expected["byte_weight"] == j / 40 and isclose(ceiling, expected["upper"], abs_tol=1e-12)
            sweep.append(ceiling)
        weight, ceiling = min(enumerate(sweep), key=lambda pair: pair[1])
        gain = ((zero_bytes - totals["correct"][0]) / bytes_, (zero_reads - totals["correct"][1]) / reads)
        assert min(gain) <= ceiling + 1e-12
        result[world] = dict(distinct_requests=len(multiplicity), logical_windows=len(variants),
                             actual_gain=gain, joint_upper=ceiling, byte_weight=weight / 40,
                             guard_vs_same_forecast=[(totals["scalar"][0]-totals["correct"][0])/bytes_,
                                                     (totals["scalar"][1]-totals["correct"][1])/reads],
                             weighted_optima_checked=len(sweep))
    return dict(physical_capacity=capacity, descriptor_bytes=descriptor, alignment=quantum,
                original_program_results_match=True, distinct_waves=len(physical),
                child_executions=3 * len(physical), strict=official["strict_joint"],
                guard=official["guard_joint"], environments=result)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), sort_keys=True, indent=2))
