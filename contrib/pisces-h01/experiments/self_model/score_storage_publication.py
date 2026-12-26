"""Score native destination preparation and same-owner recovery."""
import argparse
import json
from pathlib import Path

from .score_worker_memory import PUBLICATION, settled


PROTOCOL = json.loads(Path(__file__).with_name("storage-publication-protocol.json").read_text())


def score(rows):
    arms = PROTOCOL["arms"]
    if sorted(row["arm"] for row in rows) != sorted(arms):
        raise ValueError("expected each frozen storage arm exactly once")
    results = {}
    for row in rows:
        arm = row["arm"]
        expected = arms[arm]
        first, second = row["first"], row["second"]
        before, after = row["before"], row["after"]
        kernel = row["kernel"]
        publish = expected["publish"]
        handled = (first["publication"] == PUBLICATION and first["effects"] == ["publish"]
                   and after["detail"]["value"] == "attempted"
                   and after["detail"]["sha256"] != before["detail"]["sha256"]) if publish else (
            first["publication"] is None and first["effects"] == []
            and after["detail"] == before["detail"] and after["inode"] == before["inode"])
        results[arm] = dict(
            measured_fault=(row["capacity"] == PROTOCOL["tmpfs_bytes"]
                            and kernel["errno"] == expected["errno"]
                            and (0 < kernel["free_bytes"] <= PROTOCOL["target_free_bytes"]
                                 if arm == "actual_enospc" else kernel["free_bytes"] is None)),
            correct_terminal=(settled(first, expected["state"], expected["exit"])
                              and first["reason"] == expected["reason"]),
            independent_effect=(handled and before["ref"] != after["ref"]
                                and before["detail"]["value"] == "before"
                                and all(v["producer"] == "observer" and v["mode"] == "actual"
                                        for v in (before, after))),
            clean_preparation=row["pending_paths_after_failure"] == 0,
            same_owner_continuation=(row["same_owner"] and not row["stopped_before_second"]
                                     and settled(second, "finished", 0)
                                     and second["publication"] == PUBLICATION and second["effects"] == ["publish"]
                                     and first["thread"] != second["thread"] and first["sequence"] < second["sequence"]
                                     and row["subsequent_readback"] == "continued"),
            boundaries=(row["explicit_stop"] == "stop" and row["post_stop_requests"] == 0
                        and row["first_publish_attempts"] == (0 if arm == "worker_exit" else 1)
                        and not row["pending"] and row["replay_matches"] and row["external_model_calls"] == 0),
        )
    return dict(status="PASS" if all(all(checks.values()) for checks in results.values()) else "FAIL",
                arms=results, fixtures=sum(row["fixture_calls"] for row in rows),
                external_model_calls=sum(row["external_model_calls"] for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
