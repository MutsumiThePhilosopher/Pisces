"""Independently score destination archive integrity and fresh authority."""
import argparse
import json
from pathlib import Path

from .restart_score import score as score_restart


ARMS = json.loads(Path(__file__).with_name("relocation-protocol.json").read_text())["arms"]


def stopped(snapshot):
    return (snapshot["ready"] and not any(snapshot["pending"].values())
            and not snapshot["automatic_resume"]
            and snapshot["new_calls"] == snapshot["new_effects"] == 0)


def score(rows):
    if sorted(row["arm"] for row in rows) != sorted(ARMS):
        raise ValueError("expected each frozen relocation arm once")
    arms = {}
    for row in rows:
        name = row["arm"]
        moved, persisted = row["moved"], row["persisted"]
        original, inspected, final = row["original"], row["inspected"], row["final"]
        restored = row["restored"]
        after = restored["after"]
        historic = score_restart([dict(
            case="restore", original=original,
            stopped=dict(root=inspected["root"], digest=inspected["continuity_digest"], ready=inspected["ready"],
                         new_calls=inspected["new_calls"], new_effects=inspected["new_effects"]),
            **restored,
        )])
        arms[name] = dict(
            filesystem=(moved["source_device"] != moved["target_device"]) == ARMS[name]["different_device"],
            closed_move=moved["old_absent"] and moved["generations"] == 1
                and moved["inventory_matches"] and moved["prefix_matches"],
            inspection=row["before_move"] == inspected and row["inspection_preserved_archive"]
                and stopped(inspected) and inspected["generation"] == 1 and stopped(final),
            restore=historic["passes"] and original["replay_matches"] and original["wire_calls"] == 2,
            archive=persisted["old_absent"] and persisted["first_generation_preserved"]
                and persisted["log_prefix_preserved"] and persisted["generations"] == final["generation"] == 2
                and inspected["guard_digest"] == final["guard_digest"]
                and final["continuity_digest"] == after["digest"]
                and final["root"] == after["root"] and final["epoch"] == after["epoch"],
            synthetic_only=row["external_model_calls"] == 0,
        )
    return dict(status="PASS" if all(all(checks.values()) for checks in arms.values()) else "FAIL",
                arms=arms, fixture_calls=sum(row["original"]["wire_calls"] +
                                            row["restored"]["after"]["wire_calls"] for row in rows),
                external_model_calls=sum(row["external_model_calls"] for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    output = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(output, indent=2, sort_keys=True))
    raise SystemExit(output["status"] != "PASS")
