"""Recount the capacity experiment from its raw read receipts using the standard library."""
from collections import Counter
import gzip
import json
from math import isclose
from pathlib import Path
import sys

CAPACITIES = (32768, 65536)
WORLDS = ("packages", "stdlib")
FOREGROUND = ("foreground_bytes", "foreground_reads")
ZEROS = ("zero-guard", "zero-bytes", "zero-count", "zero-scalar", "zero-priced", "zero-floor")
AUDIT = ("other-bit", "sham-clamp/0", "sham-clamp/1")


def read_json(directory, name):
    return json.loads((directory / name).read_text())


def read_rows(directory, name):
    with gzip.open(directory / name, "rt") as stream:
        yield from map(json.loads, stream)


def count_wave(spec, receipt):
    prewarm = receipt["prewarm"]
    paths = [item[0] for item in prewarm]
    quantum, index = spec["quantum"], spec["index_bytes"]
    charged = sum(((packed + index + quantum - 1) // quantum) * quantum for _, _, _, packed in prewarm)
    if (paths != spec["plan"] or len(set(paths)) != len(paths)
            or charged != receipt["allocated"] or charged > spec["capacity"]
            or sum(item[3] for item in prewarm) != receipt["resident_bytes"]
            or len(receipt["children"]) != 2 or receipt["isolated_children"] != 2
            or not receipt["native_network_blocked"]):
        raise ValueError("prewarm bytes or isolation differ from the frozen request")
    misses = []
    logical = []
    for child in receipt["children"]:
        events = child["events"]
        if any(hit != int(path in paths) for _, path, _, _, hit in events):
            raise ValueError("read hit differs from the charged roster")
        logical.append((child["prefix_returns"], child["downstream"], child["route"],
                        [row[:4] for row in events]))
        misses.extend(size for _, _, size, _, hit in events if hit == 0)
    byte_count = sum(misses)
    return logical, dict(foreground_bytes=byte_count, foreground_reads=len(misses),
                         combined_bytes=byte_count + sum(item[1] for item in prewarm),
                         combined_reads=len(misses) + len(prewarm))


def audit(directory):
    frozen = read_json(directory, "freeze.json")["cfg"]
    agenda = read_json(directory, "jobs.json")
    result = read_json(directory, "verified.json")
    links = read_json(directory, "links.json")
    counts = {}
    for row in read_rows(directory, "native.jsonl.gz"):
        key = row["key"]
        if key in counts:
            raise ValueError("duplicate physical wave")
        counts[key] = count_wave(agenda[key], row["result"])
    if counts.keys() != agenda.keys() or len(counts) != result["native_waves"]:
        raise ValueError("missing physical wave")
    waves = Counter(spec["capacity"] for spec in agenda.values())
    roster = {(r["world"], r["seed"], r["case"], r["capacity"]): r["jobs"] for r in links}
    expected = {(world, seed, case, capacity)
                for world in WORLDS for seed in frozen["seeds"] for case in range(20)
                for capacity in CAPACITIES}
    if roster.keys() != expected or len(links) != len(expected) or set(waves) != set(CAPACITIES):
        raise ValueError("cross-capacity roster is incomplete")

    sums, baseline = {}, {}
    for (world, seed, case, capacity), choices in roster.items():
        if any(agenda[key]["capacity"] != capacity for key in choices.values()):
            raise ValueError("a paired arm used a different physical capacity")
        plain, costs = counts[choices["empty"]]
        anchor = baseline.setdefault((world, case), (plain, costs))
        if anchor != (plain, costs):
            raise ValueError("capacity or history changed the uncached public execution")
        for arm, key in choices.items():
            if arm in AUDIT:
                continue
            logical, measured = counts[key]
            if logical != plain:
                raise ValueError("cache changed the public execution")
            tally = sums.setdefault((world, capacity, arm), Counter())
            tally.update(measured)

    reference = {}
    point_checks = 0
    for world in WORLDS:
        for capacity in CAPACITIES:
            panel_name = f"{world}/{capacity}"
            panel = result["panels"][panel_name]
            best = [min(sums[world, capacity, arm][axis] for arm in ZEROS) for axis in FOREGROUND]
            if best != panel["capacity_frontier"]["best_axis_null"]:
                raise ValueError("reported null was not the strongest same-capacity arm")
            reference[panel_name] = best
            for axis, comparisons in panel["effects"].items():
                empty = sums[world, capacity, "empty"][axis]
                correct = sums[world, capacity, "correct"][axis]
                for arm, estimate in comparisons.items():
                    point = (sums[world, capacity, arm][axis] - correct) / empty
                    if not isclose(point, estimate["gain"], abs_tol=1e-12):
                        raise ValueError(f"same-capacity effect differs for {panel_name}/{axis}/{arm}")
                    point_checks += 1

    cross_checks = 0
    small, big = CAPACITIES
    for world, diagnosis in result["capacity_contrasts"].items():
        for kind, axes in diagnosis.items():
            for axis, comparisons in axes.items():
                empty = sums[world, small, "empty"][axis]
                correct_shift = sums[world, small, "correct"][axis] - sums[world, big, "correct"][axis]
                for arm, estimate in comparisons.items():
                    shift = sums[world, small, arm][axis] - sums[world, big, arm][axis]
                    delta = shift if kind == "raw_capacity_saving" else correct_shift - shift
                    if not isclose(delta / empty, estimate["gain"], abs_tol=1e-12):
                        raise ValueError(f"cross-capacity effect differs for {world}/{kind}/{axis}/{arm}")
                    cross_checks += 1
    return dict(physical_waves=dict(waves), paired_windows=len(links), matched_public_inputs=len(baseline),
                strongest_same_capacity_null=reference,
                same_capacity_point_checks=point_checks, cross_capacity_point_checks=cross_checks)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2, sort_keys=True))
