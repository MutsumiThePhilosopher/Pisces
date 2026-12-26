"""Independently total the three-operation reads and solve physical cache bounds."""
from collections import Counter, defaultdict
from hashlib import file_digest
import json
from math import isclose
from pathlib import Path
import sys

from independent_costs import loads, result_counts, rows, source_support, total


AXES = ("foreground_bytes", "foreground_reads", "combined_bytes", "combined_reads")
ZEROS = ("zero", "zero_bytes", "zero_counts", "zero_priced")


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def optimal_gain(capacity, weights, gains):
    best = [0] * (capacity + 1)
    for weight, gain in zip(weights, gains, strict=True):
        if gain <= 0:
            continue
        for room in range(capacity, weight - 1, -1):
            best[room] = max(best[room], best[room - weight] + gain)
    return best[-1]


def bound(result, entries, config):
    assert not result["prewarm"]
    reads = [event for child in result["children"] for event in child["events"]]
    assert all(event[3] == 0 for event in reads)
    counts = Counter(event[0] for event in reads)
    observed_sizes = {event[0]: event[1] for event in reads}
    counts_by_entry = [counts[entry["path"]] for entry in entries]
    sizes = [entry["size"] for entry in entries]
    assert all(observed_sizes.get(entry["path"], entry["size"]) == entry["size"] for entry in entries)
    catalog_paths = {entry["path"] for entry in entries}
    excluded = total([event for event in reads if event[0] not in catalog_paths])
    quantum = config["capacity_quantum"]
    weights = [(entry["packed_size"] + quantum - 1) // quantum for entry in entries]
    capacity = config["payload_budget"] // quantum
    foreground_gain = [size * n for size, n in zip(sizes, counts_by_entry, strict=True)]
    combined_gain = [size * (n - 1) for size, n in zip(sizes, counts_by_entry, strict=True)]
    bytes_, events = total(reads)
    gains = foreground_gain, counts_by_entry, combined_gain, [n - 1 for n in counts_by_entry]
    cost = tuple(value - optimal_gain(capacity, weights, improvement)
                 for value, improvement in zip((bytes_, events, bytes_, events), gains, strict=True))
    return cost, excluded


def audit(output, parent):
    verified = loads(output / "verified.json")
    freeze = loads(output / "freeze.json")
    lock = loads(output / "action-lock.json")
    opened = loads(output / "settlement-open.json")
    closed = loads(output / "settlement-lock.json")
    for label, filename in (("forecasts", "forecasts.jsonl.gz"), ("freeze", "freeze.json")):
        assert lock[label] == sha(output / filename)
    assert opened["action_lock"] == sha(output / "action-lock.json")
    assert lock["locked_ns"] <= opened["opened_ns"] <= closed["closed_ns"]
    assert all(sha(output / name) == expected for name, expected in closed["files"].items())

    assert all(len(row["profile"].split("+")) == count for name, count in (("catalog", 1), ("history", 2))
               for row in rows(parent / f"{name}.jsonl.gz"))
    sources = {name: source_support(parent / f"{name}.jsonl.gz", catalog=name == "catalog")
               for name in ("catalog", "history")}
    assert verified["new_catalog_acquisition"] == verified["new_history_acquisition"] == 0
    assert verified["pre_lock_triple_executions"] == 0
    config = freeze["cfg"]
    entries = loads(parent / "inventory.json")["actions"]
    links = loads(output / "links.json")
    empty_waves = {arms["empty"] for _, _, _, arms in links}
    calls, physical, coverage = {}, {}, {}
    for row in rows(output / "executions.jsonl.gz"):
        key, job, result = row["key"], row["job"], row["result"]
        assert key not in calls and len(result["children"]) == len(job[1]) == 3
        assert all(len(program.split("+")) == 3 for program, _ in job[1])
        assert 0 <= result["resident_bytes"] <= result["allocated"] <= config["payload_budget"]
        fore = total([event for child in result["children"] for event in child["events"] if event[3] == 0])
        overall = result_counts(result)
        answers = tuple(child["answer"] for child in result["children"])
        calls[key] = job[:2], answers, (*fore, *overall, result["allocated"], result["resident_bytes"])
        if key in empty_waves:
            physical[key], coverage[key] = bound(result, entries[job[0]], config)
    assert set(calls) == {key for _, _, _, arms in links for key in arms.values()}
    assert len(calls) == closed["count"] == verified["unique_native_waves"] == 1496
    assert 3 * len(calls) == verified["native_child_executions"] == 4488
    assert len(links) == verified["paired_windows"] == 240
    assert sum(1 for _ in rows(output / "forecasts.jsonl.gz")) == lock["batches"] == verified["n_closed"] == 18

    grouped = defaultdict(list)
    seen = set()
    for world, seed, offset, arms in links:
        assert (world, seed, offset) not in seen
        seen.add((world, seed, offset))
        same, response, _ = calls[arms["empty"]]
        actual = {}
        for arm, key in arms.items():
            job, answer, cost = calls[key]
            assert job == same and answer == response
            actual[arm] = cost
        grouped[world].append((same, actual, physical[arms["empty"]], coverage[arms["empty"]]))

    ceiling = loads(output / "capacity-ceiling.json")
    incidence = loads(output / "native-incidence.json")
    report = {}
    for world, panel in grouped.items():
        assert len(panel) == 120 and len({json.dumps(item[0]) for item in panel}) == 40
        sums = {}
        keys = (*AXES, "payload_budget_used", "resident_bytes")
        for arm, expected in verified["panels"][world]["actual_means"].items():
            totals = [sum(item[1][arm][index] for item in panel) for index in range(len(keys))]
            sums[arm] = totals
            assert all(isclose(total / len(panel), expected[key], abs_tol=1e-9)
                       for key, total in zip(keys, totals, strict=True))
        for i, axis in enumerate(AXES):
            ideal = sum(item[2][i] for item in panel)
            empty = sums["empty"][i]
            best_zero = min(sums[name][i] for name in ZEROS)
            candidate = sums["correct"][i]
            assert ideal <= candidate
            expected = ceiling[world]["axes"][axis]
            assert isclose((best_zero - ideal) / empty, expected["hindsight_upper_gain_over_best_zero"], abs_tol=1e-12)
            assert isclose((candidate - ideal) / empty, expected["unclaimed_gap"], abs_tol=1e-12)
        physical_empty = {arms["empty"] for name, _, _, arms in links if name == world}
        outside, outside_reads = [sum(coverage[key][i] for key in physical_empty) for i in range(2)]
        assert len(physical_empty) == 40 and outside == incidence[world]["native_bytes_outside_catalog"]
        assert outside_reads == incidence[world]["native_reads_outside_catalog"]
        report[world] = dict(logical_windows=len(panel), distinct_requests=len(physical_empty),
                             combined_bytes_saved=sums["empty"][2] - sums["correct"][2],
                             combined_reads_saved=sums["empty"][3] - sums["correct"][3],
                             out_of_catalog_physical_bytes=outside, out_of_catalog_physical_reads=outside_reads,
                             out_of_catalog_logical_bytes=sum(item[3][0] for item in panel))
    return dict(environments=report, parent_sources=sources, n_closed=18, distinct_waves=len(calls),
                executed_children=3 * len(calls), only_one_and_two_operation_support=True,
                post_freeze_settlement=True, strict=verified["strict_joint"],
                transfer_gate=verified["transfer_mechanism_joint"])


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]), Path(sys.argv[2])), sort_keys=True, indent=2))
