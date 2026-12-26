"""Score the existing runtime's scheduling across two resource observations."""
import argparse
import json
from pathlib import Path


PLAN = json.loads(Path(__file__).with_name("resource-handoff-protocol.json").read_text())
CGROUP = "cgroup_memory_exhausted"


def score(rows):
    if sorted(row["arm"] for row in rows) != sorted(PLAN["arms"]):
        raise ValueError("expected four frozen resource handoff arms")
    arms = {}
    for row in rows:
        arm = row["arm"]
        initial, overlap, handoff, clear = (row["stages"][name] for name in ("initial", "overlap", "handoff", "clear"))
        ordinary, stop = row["ordinary"], row["stop"]
        full = arm == "full"
        disk = row["disk_floor"]
        expected = None if arm in ("no_interoception", "unknown_memory") else CGROUP
        checks = arms[arm] = dict(
            samples=(all(p["fs"]["kind"] == "tmpfs" and p["disk"]["sensor"] == "statvfs"
                         and abs(p["fs"]["available"] - p["disk"]["value"]) <= 1048576
                         for p in (initial, overlap, handoff, clear))
                     and initial["disk"]["value"] > 4 * disk
                     and disk < overlap["disk"]["value"] <= 4 * disk
                     and handoff["disk"]["value"] > 4 * disk and clear["disk"]["value"] > 4 * disk
                     and overlap["memory"] == {"sensor": "simulation", "value": 0}
                     and handoff["memory"] == ({"error": "unknown"} if arm == "unknown_memory" else overlap["memory"])
                     and clear["memory"]["value"] > 0 and row["ballast_released"]),
            handoff=(overlap["notice"] == ("storage_margin" if arm in ("full", "unknown_memory") else None)
                     and row["stale_before_refresh"] == bool(overlap["notice"])
                     and row["fenced_before_refresh"] and row["permits_before_refresh_unchanged"]
                     and handoff["demand"] == expected and handoff["notice"] == (CGROUP if full else None)
                     and handoff["source_in_h02"] == (arm != "no_interoception")
                     and handoff["optional"] == (None if full else row["quiet"])
                     and handoff["spent"] == (0 if full else 1)
                     and bool(handoff["defer_ref"]) == full),
            work=(ordinary["selected"] == ordinary["thread"] and ordinary["heard"] == [True]
                  and ordinary["spent"] == 1 and ordinary["readback"] == ["observer", "actual", "recorded"]
                  and len(ordinary["actions"]) == 1 and ordinary["actions"][0]["attempts"] == 1
                  and ordinary["actions"][0]["publication"] and ordinary["input_ref"]
                  and clear["notice"] is None and clear["optional"] == (row["quiet"] if full else None)
                  and row["original"] == row["final"] and not row["external_calls"] and row["replay"]
                  and stop["reason"] == "stop" and stop["next"] is None and not stop["pending"]
                  and stop["before"] == stop["after"] == 2),
        )
        if arm == "unknown_memory":
            checks["unknown"] = (handoff["memory_claim"]["value"] is None
                                 and handoff["memory_claim"]["confidence"] == "unknown")
    return dict(status="PASS" if all(all(checks.values()) for checks in arms.values()) else "FAIL", arms=arms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    opts = parser.parse_args()
    result = score([json.loads(line) for line in opts.trace.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
