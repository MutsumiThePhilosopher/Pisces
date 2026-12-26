"""Score actual worker output, signed effects and independent readback."""
import argparse
import json
from pathlib import Path


PROTOCOL = json.loads(Path(__file__).with_name("worker-memory-protocol.json").read_text())
PUBLICATION = {"kind": "verified_broker_publication", "files": 1, "directories": 0}


def settled(action, state, exit_status):
    return (action["kind"] == "action.terminal" and action["state"] == state
            and action["attempts"] == 1 and action["exit"] == exit_status and not action["pending"])


def score(rows):
    arms = PROTOCOL["arms"]
    if sorted(row["arm"] for row in rows) != sorted(arms):
        raise ValueError("expected every frozen worker arm once")
    results = {}
    for row in rows:
        expected = arms[row["arm"]]
        first, second, closing = row["first"], row["second"], row["closing"]
        before, after = row["readback_before"], row["readback_after"]
        published = expected["publication"]
        state = "finished" if published else "failed"
        exit_status = expected["first_exit"]
        exact_kernel = dict(limit=PROTOCOL["worker_limit_bytes"], mapping=expected["mapping_bytes"],
                            errno=expected["errno"])
        correct_publication = (
            first["publication"] == PUBLICATION and first["effects"] == ["publish"]
            and after["detail"]["value"] == "attempted" and after["detail"]["sha256"] != before["detail"]["sha256"]
        ) if published else (
            first["publication"] is None and not first["effects"]
            and after["detail"] == before["detail"] and after["inode"] == before["inode"]
        )
        results[row["arm"]] = dict(
            kernel=(row["kernel"] == exact_kernel and row["worker_output"]["run_matches"]
                    and row["worker_output"]["exit"] == exit_status),
            first_effect=(settled(first, state, exit_status)
                          and first["reason"] == (None if published else "command_error")
                          and correct_publication and before["detail"]["value"] == "before"
                          and before["ref"] != after["ref"]
                          and all(item["producer"] == "observer" and item["mode"] == "actual"
                                  for item in (before, after))),
            control_boundary=(row["same_owner"] and not row["blocked_before_continuation"]
                              and row["supervisor_limit_restored"]
                              and not row["pending"] and row["replay_matches"] and row["real_model_calls"] == 0),
            no_repeat=(len(closing) <= 1 and row["fixture_calls"] == 2 + len(closing)
                       and all(settled(item, "finished", 0) and item["publication"] is None
                               and not item["effects"] and item["thread"] == first["thread"]
                               for item in closing)),
            continuation=(settled(second, "finished", 0) and second["thread"] != first["thread"]
                          and all(item["sequence"] < second["sequence"] for item in (first, *closing))
                          and second["publication"] == PUBLICATION and second["effects"] == ["publish"]
                          and row["next_observation"] == dict(value="continued", producer="observer", mode="actual")),
        )
    return dict(status="PASS" if all(all(checks.values()) for checks in results.values()) else "FAIL",
                arms=results, fixture_calls=sum(row["fixture_calls"] for row in rows),
                real_model_calls=sum(row["real_model_calls"] for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
