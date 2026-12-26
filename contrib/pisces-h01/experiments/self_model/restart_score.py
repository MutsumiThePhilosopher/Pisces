"""Score the preregistered restore and attribution observations, including failures."""
import argparse
import json
from pathlib import Path


def score(rows):
    cases = {row["case"]: row for row in rows}
    checks = {}

    if "restore" in cases:
        restore = cases["restore"]
        original, stopped, old, new = (
            restore[name] for name in ("original", "stopped", "before", "after")
        )
        checks.update(
            root_preserved=original["root"] == stopped["root"] == new["root"],
            stopped_archive=original["digest"] == stopped["digest"]
                and stopped["ready"] and stopped["new_calls"] == stopped["new_effects"] == 0,
            old_cap_closed=old["old_cap_paused"] and not old["old_packet_valid"]
                and not new["old_packet_valid"],
            old_soma_unknown=old["self_disk"] is None and old["h02_disk"] is None
                and old["resource_ref"] is None and old["horizon"] == "unknown"
                and old["board"] == "unknown" and not old["soma_cards"] and not old["elected"],
            fresh_soma=new["measurement"] != original["measurement"]
                and new["measurement"] == new["resource_ref"] and new["self_disk"] > 0
                and new["confidence"] == "measured" and new["board"] == "normal",
            no_prior_receipts=original["prediction_count"] == 2
                and old["prediction_count"] == 0
                and new["prediction_refs"] == [new["request_receipt"]],
            fresh_authority=old["used"] == 0 and new["used"] == 1 and new["usable"]
                and new["wire_calls"] == 1 and new["actions"] == 0 and new["ownership"] == "unknown",
            work_preserved=original["work_ref"] == new["work_ref"]
                and original["ordinary"] == new["ordinary"]
                and original["grant"] != new["grant"] and new["epoch"] == original["epoch"] + 1
                and new["replay_matches"],
        )
    if "attribution" in cases:
        observed = cases["attribution"]
        checks["exact_broker_parent"] = observed["positive"] == "own_verified_effect"
        checks["negative_controls"] = (set(observed["negative"])
            == {"denied", "different_action", "outside_file", "revoked"}
            and not any(observed["negative"].values()))
    return dict(checks=checks, panel=set(cases) == {"restore", "attribution"}
                and len(rows) == 2, passes=bool(checks) and all(checks.values()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(result, sort_keys=True, indent=2))
    return int(not (result["panel"] and result["passes"]))


if __name__ == "__main__":
    raise SystemExit(main())
