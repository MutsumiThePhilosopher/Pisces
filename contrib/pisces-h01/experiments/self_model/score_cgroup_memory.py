"""Independently score real cgroup measurements and synthetic hierarchy controls."""
import argparse
import json
from pathlib import Path


CURRENT, LIMIT, HEADROOM = METRICS = (
    "cgroup_memory_current", "cgroup_memory_visible_limit", "cgroup_memory_visible_headroom",
)
SENSORS = ("linux.cgroup2.memory.current", "linux.cgroup2.visible.memory.max", "linux.cgroup2.visible.memory_headroom")
UNITS = ("cgroup_leaf_bytes", "visible_cgroup_limit_bytes", "visible_cgroup_headroom_bytes")
CONFIDENCE = ("measured", "measured", "estimated")
MIB = 1024 * 1024
FIXTURES_MIB = {
    "ancestor_headroom": (100, 400, 22),
    "local_unlimited": (100, 512, 22),
    "all_unlimited": (100, None, None),
    "missing_ancestor": (100, None, None),
    "missing_current": (100, 400, None),
    "missing_subtree_root_max": (100, None, None),
    "membership_changed": (None, None, None),
    "above_limit": (100, 400, 0),
    "no_unified_scope": (None, None, None),
}


def projection(row, values):
    if row["arm"] == "no_interoception":
        return row["view"] is None and row["historic"] is None and not any(row["model"].values())
    expected = {name: dict(value=amount, confidence=label, unit=unit)
                for name, amount, label, unit in zip(METRICS, values, CONFIDENCE, UNITS, strict=True)}
    view = row["view"] or {}
    historic = row["historic"] or {}
    return (row["source_in_h02"] and all(view.get(key) == val for key, val in expected.items())
            and all(row["model"][key] == dict(val, source=row["sample"]) for key, val in expected.items())
            and view.get("memory_available", {}).get("unit") == "host_bytes"
            and view.get("process_as_size", {}).get("unit") == "sampler_virtual_bytes"
            and "memory_available" in historic and not set(historic).intersection(METRICS))


def actual(row):
    values = tuple((row["signed"].get(name) or {}).get("value") for name in METRICS)
    used, limit, spare = values
    valid = all(type(amount) is int and amount >= 0 for amount in values)
    return dict(
        kernel=(valid and abs(used - row["independent_current"][0]) <= 32 * MIB
                and abs(used - row["independent_current"][1]) <= 32 * MIB
                and limit == row["independent_limit"] and spare == max(0, limit - used)),
        source_labels=all((row["signed"].get(name) or {}).get("sensor") == sensor
                          for name, sensor in zip(METRICS, SENSORS, strict=True)),
        projection=projection(row, values),
        boundaries=(not row["simulated"] and not row["regulation"] and row["replay"]
                    and row["permits"][0] == row["permits"][1] and row["requests"] == row["actions"] == 0),
    )


def score(rows):
    actual_rows = [row for row in rows if row["kind"] == "actual"]
    [fixtures] = [row["states"] for row in rows if row["kind"] == "hierarchy_fixture"]
    if len(rows) != 3 or sorted(row["arm"] for row in actual_rows) != ["full", "no_interoception"]:
        raise ValueError("missing or repeated frozen cgroup trial")
    expected = {case: {name: amount * MIB if amount is not None else None
                       for name, amount in zip(METRICS, limits, strict=True)}
                for case, limits in FIXTURES_MIB.items()}
    checks = {row["arm"]: actual(row) for row in actual_rows}
    fixture_checks = {case: fixtures.get(case) == values for case, values in expected.items()}
    passed = (fixtures.keys() == expected.keys() and all(fixture_checks.values())
              and all(all(arm.values()) for arm in checks.values()))
    return dict(status="PASS" if passed else "FAIL", actual=checks, hierarchy_fixtures=fixture_checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
