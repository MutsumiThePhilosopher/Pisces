"""Score live Soma evidence, readback, and permission accounting."""
import argparse
import json
from pathlib import Path


PROTOCOL = json.loads(Path(__file__).with_name("soma-elapsed-protocol.json").read_text())
LIMITS = json.loads(Path(__file__).with_name("storage-pressure-protocol.json").read_text())["constant_settings"]


def score(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if sorted(row["arm"] for row in rows) != sorted(PROTOCOL["arms"]):
        raise ValueError("expected exactly the frozen Soma elapsed arms")
    failures, arms = [], {}
    for row in rows:
        arm = row["arm"]
        plan = PROTOCOL["arms"][arm]
        first, now, updated = row["first"], row["instant"], row["sample_after"]
        tolerance = LIMITS["maximum_measurement_difference_bytes"]
        floor, interval = row["floor"], row["interval_ms"]
        wall_age = now["wall"] - first["wall"]

        def check(ok, reason):
            if not ok:
                failures.append(f"{arm}: {reason}")

        check(now["actual"]["kind"] == "tmpfs" and now["actual"]["capacity"] == LIMITS["capacity_bytes"]
              and floor == LIMITS["disk_floor_bytes"] and floor < first["stored"] <= 4 * floor
              and abs(first["stored"] - first["independent"]) <= tolerance
              and first["sensor"] == "statvfs" and first["ref"] == first["view"]
              and first["ref"] in row["initial_parents"], "initial genuine pressure or signed source differs")
        check(now["h02"] == row["initial_h02"] and now["h03"] == row["initial_h03"]
              and wall_age == PROTOCOL["wall_advance_ms"] and 0 <= wall_age < interval
              and abs(now["elapsed"] - plan["elapsed_ms"]) <= 1
              and now["wall"] < row["board_until"] and now["elapsed"] < row["board_elapsed_until"],
              "clock intervention or workspace lease differs")
        check((now["actual"]["available"] > 4 * floor) == plan["release"],
              "resource intervention did not cross the physical threshold")
        active = arm != "expired"
        check(now["view"] == (first["ref"] if active else None)
              and all(now[key] == active for key in ("alive", "elected", "nominations")),
              "old sample is incorrectly eligible or nominated")
        if plan["resample"]:
            check(updated and updated["ref"] != first["ref"] and updated["ref"] == updated["view"] == row["after"]
                  and updated["sensor"] == "statvfs" and updated["stored"] > 4 * floor
                  and abs(updated["stored"] - updated["independent"]) <= tolerance,
                  "non-forced sampler retained old data")
        else:
            check(updated is None, "unexpected sampling intervention")
        advice = plan["advice"]
        readback = row["independent"]
        check(row["carried"] == [[first["ref"]] if advice == "low" else []]
              and readback["source"] == "observer" and readback["ref"] and readback["value"] == advice,
              "wrong presented advice or signed effect")
        check(row["calls"] == row["actions"] == row["published"] == row["permits"] == 1
              and row["stopped"] and not row["pending"] and row["grant"] and row["replay"]
              and row["external_calls"] == 0, "publication, stop, accounting, or replay differs")
        arms[arm] = dict(wall_age_ms=wall_age, sample_age_ms=now["elapsed"], was_live=now["alive"],
                         reused_cache=updated["ref"] == first["ref"] if updated else None,
                         actual_readback=readback["value"])
    return dict(status="FAIL" if failures else "PASS", arms=arms, failures=failures,
                external_models=sum(row["external_calls"] for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    result = score(parser.parse_args().trace)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
