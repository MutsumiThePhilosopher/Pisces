"""Score signed address-space observations independently of the sampler."""
import argparse
import json
from pathlib import Path


PROTOCOL = json.loads(Path(__file__).with_name("process-memory-protocol.json").read_text())
SIZE, LIMIT, HEADROOM = METRICS = ("process_as_size", "process_as_limit", "process_as_headroom")
SENSORS = ("linux.proc.statm", "posix.rlimit_as.soft", "process.as_headroom")
CONFIDENCE = ("measured", "measured", "estimated")
UNKNOWN = {"error": "unknown"}
TOLERANCE = PROTOCOL["size_tolerance_bytes"]


def signed_value(stage, name):
    return (stage["signed"][name] or {}).get("value")


def near(value, expected):
    return type(value) is int and abs(value - expected) <= TOLERANCE


def changes(before, after, amount, field):
    first, second = field(before), field(after)
    return type(first) is int and type(second) is int and near(second - first, amount)


def measurement(stage):
    size = signed_value(stage, SIZE)
    limit = signed_value(stage, LIMIT)
    return (near(size, stage["kernel_size"]) and limit == stage["kernel_limit"]
            and signed_value(stage, HEADROOM) == max(0, limit - size)
            and all(stage["signed"][name]["sensor"] == sensor for name, sensor in zip(METRICS, SENSORS)))


def view_matches(stage):
    if not stage["source_in_h02"] or not stage["view"]:
        return False
    host = stage["view"].get("memory_available")
    if not host or host["unit"] != "host_bytes" or host["confidence"] != "estimated":
        return False
    for name, confidence in zip(METRICS, CONFIDENCE):
        expected = dict(value=signed_value(stage, name), confidence=confidence, unit="sampler_virtual_bytes")
        if stage["view"].get(name) != expected or stage["model"][name] != dict(expected, source=stage["sample"]):
            return False
    return True


def source_boundaries(row):
    missing_size = row["controls"]["missing_size"]
    missing_limit = row["controls"]["missing_limit"]
    infinite = row["controls"]["infinite_limit"]
    return (missing_size[SIZE] == missing_size[HEADROOM] == UNKNOWN
            and missing_size[LIMIT] == dict(value=row["applied_limit"], sensor=SENSORS[1])
            and all(missing[HEADROOM] == missing[LIMIT] == UNKNOWN
                    and (missing[SIZE] or {}).get("sensor") == SENSORS[0]
                    and type(missing[SIZE]["value"]) is int for missing in (missing_limit, infinite)))


def score(rows):
    if sorted(row["arm"] for row in rows) != sorted(PROTOCOL["arms"]):
        raise ValueError("expected each frozen address-space arm once")
    results = {}
    for row in rows:
        stages = row["stages"]
        if [stage["name"] for stage in stages] != PROTOCOL["stages"]:
            raise ValueError("stage roster differs from protocol")
        initial, cached, mapped, restored = stages
        active = (initial, mapped, restored)
        jump = PROTOCOL["mapping_bytes"]
        oracle = lambda stage: stage["kernel_size"]
        observed = lambda stage: signed_value(stage, SIZE)
        full = row["arm"] == "full"
        legacy = row["legacy_view"]
        results[row["arm"]] = dict(
            independent_mapping=(changes(initial, cached, jump, oracle)
                                 and changes(initial, mapped, jump, oracle)
                                 and changes(mapped, restored, -jump, oracle)),
            signed_measurement=all(measurement(stage) for stage in active),
            signed_mapping=changes(initial, mapped, jump, observed) and changes(mapped, restored, -jump, observed),
            sample_window=(initial["sample"] == cached["sample"] and initial["signed"] == cached["signed"]
                           and len({stage["sample"] for stage in active}) == 3),
            view=(all(view_matches(stage) for stage in stages) if full
                  else all(stage["view"] is None and not any(stage["model"].values()) for stage in stages)),
            compatibility=(legacy is not None and "memory_available" in legacy
                           and not any(name in legacy for name in METRICS)) if full else legacy is None,
            unknown_sources=source_boundaries(row),
            boundaries=(row["restored"] and row["replay_matches"] and not row["final_regulation"]
                        and row["provider_calls"] == row["actions"] == 0
                        and row["original_permits"] == row["remaining_permits"]
                        and (row["original_limit"] is None or row["applied_limit"] <= row["original_limit"])
                        and all(stage["kernel_limit"] == row["applied_limit"]
                                and stage["permits"] == row["original_permits"]
                                and not stage["simulated"] and not stage["regulation"] for stage in stages)),
        )
    return dict(status="PASS" if all(all(arm.values()) for arm in results.values()) else "FAIL", checks=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    output = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(output, indent=2, sort_keys=True))
    raise SystemExit(output["status"] != "PASS")
