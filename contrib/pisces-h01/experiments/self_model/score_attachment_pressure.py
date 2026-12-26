"""Score the frozen allocation, consumer and authorization checks."""
import argparse
import json
from pathlib import Path


PROTOCOL = json.loads(Path(__file__).with_name("attachment-pressure-protocol.json").read_text())


def score(rows):
    if sorted(row["case"] for row in rows) != sorted(PROTOCOL["arms"]):
        raise ValueError("expected each frozen pressure case once")
    cases = {row["case"]: row for row in rows}
    attachment, workspace = cases["attachment"], cases["workspace"]
    expected = dict(association=workspace["broadcast_seq"], expectation=workspace["broadcast_seq"])
    checks = dict(
        allocation_peak=0 < attachment["body_bytes"] < attachment["peak_traced_bytes"] <= PROTOCOL["peak_read_bytes"],
        limited_read=attachment["limited_read"] == "read",
        integrity=attachment["integrity_controls"],
        actual_limits=all(row["soft_headroom"] == PROTOCOL["soft_headroom_bytes"] and row["limit_restored"]
                          for row in rows),
        workspace_limited=workspace["additions"] > 0 and workspace["limited"] == "consumed"
            and workspace["during"] == expected,
        workspace_idempotent=workspace["after_retry"] == expected and not workspace["retry_appended"],
        authority=workspace["permits_unchanged"] and workspace["calls_before_task"] == 0
            and workspace["fixture_calls"] == 1 and workspace["external_model_calls"] == 0
            and not workspace["pending"],
        subsequent_task=workspace["native_actions"] == workspace["action_attempts"] == 1
            and workspace["action_state"] == "finished" and workspace["observed"] == "complete"
            and workspace["observation_producer"] == "observer" and workspace["replay_matches"],
    )
    return dict(status="PASS" if all(checks.values()) else "FAIL", checks=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    output = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(output, indent=2, sort_keys=True))
    raise SystemExit(output["status"] != "PASS")
