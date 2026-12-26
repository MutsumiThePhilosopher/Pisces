"""Recalculate software-read costs from child events and logical replay links."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys


def rows(path):
    with gzip.open(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def loads(path):
    return json.loads(path.read_text())


def total(events):
    return [sum(event[1] for event in events), len(events)]


def result_counts(result):
    assert result["native_network_blocked"] and result["isolated_children"] == len(result["children"])
    events = [event for child in result["children"] for event in child["events"] if event[3] == 0]
    return total([*events, *result["prewarm"]])


def source_support(path, catalog=False):
    answers = defaultdict(lambda: {"programs": 0, "reads": 0, "bytes": 0})
    bodies = defaultdict(set)
    for row in rows(path):
        world, result = row["world"], row["result"]
        amount, reads = result_counts(result)
        a = answers[world]
        a["programs"] += len(result["children"])
        a["reads"] += reads
        a["bytes"] += amount
        if catalog:
            bodies[world].update((event[0], event[1])
                                 for child in result["children"] for event in child["events"])
    for world, sources in bodies.items():
        answers[world]["builder_reads"] = 4 * len(sources)
        answers[world]["builder_bytes"] = 4 * sum(size for _, size in sources)
    return dict(answers)


def audit(output, parent):
    verified = loads(output / "verified.json")
    by_seed = loads(output / "cost-by-seed.json")
    catalog = source_support(output / "catalog.jsonl.gz", catalog=True)
    history = source_support(output / "history.jsonl.gz")
    reference = source_support(parent / "real-pair-reference.jsonl.gz")
    calls = {}
    for row in rows(output / "executions.jsonl.gz"):
        key, job, result = row["key"], row["job"], row["result"]
        assert key not in calls and len(result["children"]) == 3
        answers = tuple(child["answer"] for child in result["children"])
        calls[key] = (job[:2], answers, result_counts(result))
    logical = defaultdict(list)
    seen = set()
    for world, seed, offset, links in loads(output / "links.json"):
        assert (world, seed, offset) not in seen
        seen.add((world, seed, offset))
        group = {arm: calls[key] for arm, key in links.items()}
        baseline = group["empty"]
        assert all(task == baseline[0] and answer == baseline[1] for task, answer, _ in group.values())
        logical[world].append((seed, offset, baseline[0], group))
    linked = {key for _, _, _, links in loads(output / "links.json") for key in links.values()}
    assert set(calls) == linked and len(calls) == verified["unique_native_waves"] == 1440
    count_batches = sum(1 for name in ("forecasts", "full-forecasts")
                        for _ in rows(output / f"{name}.jsonl.gz"))
    assert count_batches == verified["n_closed"] == 36
    report = {}
    for world, replays in logical.items():
        seed_costs = by_seed[world]
        summaries = {}
        for label, expected in seed_costs.items():
            selected = replays if label == "pooled_logical" else [r for r in replays if str(r[0]) == label]
            assert len(selected) == expected["windows"] == (135 if label == "pooled_logical" else 45)
            assert len({json.dumps(task) for _, _, task, _ in selected}) == 45
            observed = {}
            for arm, arms_expected in expected["online"].items():
                totals = [group[arm][2] for _, _, _, group in selected]
                units = {"bytes": sum(cost[0] for cost in totals), "reads": sum(cost[1] for cost in totals)}
                assert units == arms_expected
                observed[arm] = units
            margins = {field: {} for field in ("sparse_saving_over_empty", "sparse_saving_over_full_with_startup",
                                               "sparse_extra_over_empty_from_zero")}
            for unit in ("bytes", "reads"):
                common = history[world][unit] + catalog[world][unit] + catalog[world]["builder_" + unit]
                margins["sparse_saving_over_empty"][unit] = observed["empty"][unit] - observed["correct"][unit]
                margins["sparse_saving_over_full_with_startup"][unit] = (
                    observed["full_correct"][unit] - observed["correct"][unit] + reference[world][unit])
                margins["sparse_extra_over_empty_from_zero"][unit] = common - margins["sparse_saving_over_empty"][unit]
            assert all(expected[measure] == value for measure, value in margins.items())
            summaries[label] = margins
        report[world] = summaries
    return dict(unique_waves=len(calls), actual_child_executions=3 * len(calls), sealed_batches=count_batches,
                fixed_program_outcomes_match=True, per_horizon=report,
                catalog=catalog, history=history, full_calibration_reference=reference,
                strict_joint=verified["strict_joint"], full_noninferior_joint=verified["full_noninferior_joint"])


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]), Path(sys.argv[2])), sort_keys=True, indent=2))
