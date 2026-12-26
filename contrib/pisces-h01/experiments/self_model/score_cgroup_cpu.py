"""Check independently observed CPU quota, affinity and signed H02 scope."""
import argparse
import json
from pathlib import Path


PROTOCOL = json.loads(Path(__file__).with_name("cgroup-cpu-protocol.json").read_text())
QUOTA = "cgroup_cpu_visible_quota"
CEILING = "cpu_visible_ceiling"
USAGE = "cgroup_cpu_usage"
PERIODS = "cgroup_cpu_throttled_periods"
STATS = (USAGE, PERIODS)
NAMES = (*STATS, QUOTA, CEILING)


def score(rows):
    trials = {r["arm"]: r for r in rows if r["kind"] == "actual"}
    fixtures = [r for r in rows if r["kind"] == "hierarchy"]
    if sorted(trials) != sorted(PROTOCOL["actual_arms"]) or len(fixtures) != 1 or len(rows) != 3:
        raise ValueError("missing or duplicate frozen arm")
    results = {}
    for name, trial in trials.items():
        phases = trial["phases"]
        if [row["phase"] for row in phases] != PROTOCOL["actual_phases"]:
            raise ValueError("unexpected scope sequence")
        enabled = name == "full"
        reads = []
        for row in phases:
            affinity = row["affinity"]
            quota, period = row["cpu_max"]
            values = {QUOTA: quota * 1000 // period, CEILING: min(affinity * 1000, quota * 1000 // period)}
            values.update({metric: row["sampled"][metric] for metric in STATS})
            exact_values = all(row["sampled"][metric] == value for metric, value in values.items())
            bounded = all(type(values[metric]) is int and row["before"][metric] <= values[metric] <= row["after"][metric]
                          for metric in STATS)
            present = all(
                row["model"].get(metric) == dict(value=values[metric], source=row["ref"],
                    confidence="measured" if metric in STATS else "estimated", unit=PROTOCOL["units"][metric])
                for metric in NAMES
            ) if enabled else all(row["model"].get(metric) is None for metric in NAMES)
            view = {metric: row["visible"].get(metric) for metric in (QUOTA, CEILING)}
            expected = {metric: dict(value=values[metric], confidence="estimated", unit=PROTOCOL["units"][metric])
                        if enabled else None for metric in (QUOTA, CEILING)}
            reads.append(exact_values and bounded and present and view == expected and not row["simulated"]
                         and row["source_in_h02"] == enabled and row["older_view_has_new_readings"] is False)
        results[name] = dict(readings=all(reads),
                             affinity_control=phases[0]["affinity"] > 1 and phases[1]["affinity"] == 1
                                 and phases[0]["affinity"] == phases[2]["affinity"]
                                 and all(type(phase["sampled"][CEILING]) is int for phase in phases)
                                 and phases[0]["sampled"][CEILING] > phases[1]["sampled"][CEILING]
                                 and phases[0]["sampled"][CEILING] == phases[2]["sampled"][CEILING],
                             boundaries=trial["replay"] and trial["before_permits"]==trial["after_permits"]
                                 and trial["requests"]==PROTOCOL["max_model_requests"]
                                 and trial["actions"]==PROTOCOL["max_actions"])
    fixture = fixtures[0]
    results["hierarchy"] = dict(ratios=fixture["quotas"]==PROTOCOL["synthetic_quota_cases"],
                                separate_counter=fixture["missing_parent_usage"]==123456
                                and fixture["duplicate_usage_unknown"] and fixture["moved_all_unknown"])
    return dict(status="PASS" if all(all(arm.values()) for arm in results.values()) else "FAIL", arms=results,
                external_model_requests=sum(r["requests"] for r in trials.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
