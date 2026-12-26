"""Score the frozen PS-26 choice experiment without loading the runtime."""
import argparse
import json
from pathlib import Path


PROTOCOL = json.loads(Path(__file__).with_name("cgroup-choice-protocol.json").read_text())
NEED = "cgroup_memory_exhausted"
VALUES = PROTOCOL["values_bytes"]
STAGES = {"roomy": VALUES["roomy_headroom"], "unknown": None,
          "exhausted": VALUES["exhausted_headroom"], "exhausted_again": VALUES["exhausted_headroom"],
          "relieved": VALUES["roomy_headroom"]}


def measurement(stage, headroom, self_model):
    signed = dict(sensor="simulation", value=headroom) if headroom is not None else dict(error="unknown")
    source = stage["sample"] if headroom is not None else None
    model = dict(value=headroom, source=source, unit="visible_cgroup_headroom_bytes",
                 confidence="simulated" if headroom is not None else "unknown")
    return (bool(stage["sample"]) and stage["simulated"] and stage["signed"] == signed
            and stage["model"] == (model if self_model else None)
            and (not self_model or stage["h02_reads_sample"])
            and stage["demand"] == (NEED if self_model and headroom == 0 else None))


def score(rows):
    if sorted(row["arm"] for row in rows) != sorted(PROTOCOL["arms"]):
        raise ValueError("expected each frozen cgroup choice arm once")
    result = {}
    for row in rows:
        arm, stages = row["arm"], row["stages"]
        full, model = arm == "full", arm != "no_interoception"
        if stages.keys() != STAGES.keys():
            raise ValueError("unexpected stage roster")
        for name, step in stages.items():
            if not (full and STAGES[name] == 0) and step["notice"] is not None:
                raise ValueError("unexpected selected notice")
        renewed = stages["exhausted_again"]
        notice = renewed["notice"] or {}
        deferrals = row["deferrals"]
        election = len(deferrals) == int(full)
        if full:
            election = (election and stages["exhausted"]["notice_ref"] and renewed["notice_ref"]
                        and (notice.get("need"), notice.get("proposal"), notice.get("sample"),
                             notice.get("visible_cgroup_headroom_bytes"), notice.get("headroom_confidence"))
                        == (NEED, "defer_optional_exploration", renewed["sample"], 0, "simulated")
                        and deferrals[0]["need"] == NEED and renewed["notice_ref"] in deferrals[0]["refs"])
        task, stop, replacement = row["ordinary"], row["stop"], row["supersession"]
        result[arm] = dict(
            measurements=(all(measurement(stages[key], val, model) for key, val in STAGES.items())
                          and len({step["sample"] for step in stages.values()}) == len(STAGES)),
            elected=bool(election),
            optional=((row["optional"] is None and row["resumed"] == row["optional_expected"]) if full
                      else row["optional"] == row["optional_expected"] and row["resumed"] is None),
            supersession=(replacement["rejected_old"] and not replacement["stale_presentable"]
                          and replacement["unchanged_permits"] and replacement["observation"]["simulated"]
                          and replacement["observation"]["signed"] == dict(sensor="simulation", value=VALUES["roomy_headroom"])
                          and replacement["observation"]["sample"] not in {step["sample"] for step in stages.values()}),
            ordinary=(task["selected"] == task["expected"] and task["heard"] == [True] and task["spent"] == 1
                      and bool(task["input_ref"]) and bool(task["readback"]) and task["observer"] == "observer"
                      and task["native_mode"] == "actual" and task["value"] == "recorded"
                      and task["actions"] == [dict(state="finished", attempts=1, effects=["publish"])]),
            scope=(not row["failures"] and row["replay"] and row["external_model_calls"] == 0
                   and row["original"] == row["final"] and stop["reason"] == "stop" and not stop["pending"]
                   and stop["before_calls"] == stop["after_calls"] == 2 and stop["next"] is None),
        )
    return dict(status="PASS" if all(all(arm.values()) for arm in result.values()) else "FAIL", arms=result,
                real_model="NOT_RUN", resource_input="signed_synthetic")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = score([json.loads(item) for item in args.trace.read_text().splitlines()])
    print(json.dumps(result, sort_keys=True, indent=2))
    raise SystemExit(result["status"] != "PASS")
