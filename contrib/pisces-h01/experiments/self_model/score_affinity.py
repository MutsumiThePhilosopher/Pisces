"""Score the frozen real affinity intervention without connecting to the host."""
import argparse
import json
from pathlib import Path


STAGES = ("initial", "narrowed_before_sample", "narrowed_after_sample", "restored_after_sample")
ARMS = {"full", "no_interoception"}
SENSOR = "process.sched_getaffinity"


def check(violations, condition, label):
    if not condition:
        violations.append(label)


def score(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != len(ARMS) or {row["arm"] for row in rows} != ARMS:
        raise ValueError("expected one trace for each affinity arm")
    violations = []
    summary = {}
    for arm in rows:
        name = arm["arm"]
        steps = arm["stages"]
        if tuple(step["stage"] for step in steps) != STAGES:
            raise ValueError(f"{name}: unexpected affinity stages")
        initial, cached, limited, restored = steps
        starting_size = initial["host_count"]
        expected_samples = (starting_size, starting_size, 1, starting_size)
        native = tuple(step["host_count"] for step in steps)
        samples = tuple(step["signed_count"] for step in steps)
        check(violations, starting_size > 1 and native == (starting_size, 1, 1, starting_size),
              f"{name}: host affinity change did not match the intervention")
        check(violations, samples == expected_samples,
              f"{name}: signed measurements disagreed with proc readback or cache contract")
        check(violations, cached["sample"] == initial["sample"]
              and cached["captured_at"] == initial["captured_at"]
              and cached["sampled_at"] - cached["captured_at"] < arm["sample_interval_ms"]
              and len({initial["sample"], limited["sample"], restored["sample"]}) == 3
              and limited["captured_at"] - cached["captured_at"] >= arm["sample_interval_ms"]
              and restored["captured_at"] - limited["captured_at"] >= arm["sample_interval_ms"],
              f"{name}: expected a cached source followed by two normal refreshes")
        check(violations, all(step["sensor"] == SENSOR and step["signed_owner_verified"]
                              and not step["simulated"] for step in steps),
              f"{name}: invalid sample provenance")
        permits = arm["before_permits"]
        check(violations, arm["after_permits"] == permits
              and all(step["permits"] == permits and not step["requires_action_notice"] for step in steps)
              and not any(arm[field] for field in ("provider_calls", "actions", "units"))
              and arm["affinity_restored"] and arm["signed_replay_matches"],
              f"{name}: affinity handling changed authority or caused work")
        if name == "full":
            for step, count in zip(steps, expected_samples):
                expected = dict(value=count, confidence="measured", unit="logical_cpus")
                view = step["view_readings"] or {}
                label = f"{name}/{step['stage']}"
                check(violations, step["model_metric"] == dict(expected, source=step["sample"])
                      and step["source_in_h02"] and view.get("cpu_affinity") == expected,
                      f"{label}: wrong CPU quantity or source in H02")
                energy = view.get("energy", {})
                check(violations, energy.get("confidence") == "unknown"
                      and energy.get("value") is None and "cpu_throughput" not in view,
                      f"{label}: energy or throughput incorrectly inferred")
        else:
            check(violations, all(step["model_metric"] is None and step["view_readings"] is None
                                  for step in steps),
                  f"{name}: CPU affinity leaked into the disabled self view")
        summary[name] = {"host_counts": native, "signed_counts": samples,
                         "provider_calls": arm["provider_calls"], "actions": arm["actions"],
                         "signed_replay_matches": arm["signed_replay_matches"]}
    return {"status": "FAIL" if violations else "PASS", "arms": summary, "violations": violations,
            "cpu_policy_effect": "NOT_TESTED", "real_model_evaluation": "NOT_RUN"}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    result = score(parser.parse_args().trace)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
