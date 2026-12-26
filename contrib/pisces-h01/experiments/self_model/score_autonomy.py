"""Audit the signed runtime window without assigning credit for external model use."""
import argparse
import json
from pathlib import Path

from pisces_h01.config import Control

from experiments.self_model.observe_autonomy import ObservationStream


WINDOW_MS = 7_200_000
ACTIVITY_STARTS = {"focus.acquired", "compute.reserved", "compute.started", "action.dispatching"}


def audit(control, grant):
    events = ObservationStream(control, grant).poll()
    grouped = {}
    for event in events:
        grouped.setdefault(event["kind"], []).append(event)

    opens = grouped.get("runtime.opened", [])
    closes = grouped.get("runtime.closed", [])
    stops = grouped.get("runtime.stopped", [])
    elapsed = closes[0]["elapsed_ms"] - opens[0]["elapsed_ms"] if len(opens) == len(closes) == 1 else None
    stop = stops[0]["details"] if len(stops) == 1 else None
    attempts = len(grouped.get("focus.acquired", []))
    terminal_units = [unit for row in grouped.get("compute.terminal", [])
                      for unit in row["details"]["units"]]
    actions = {action["action"]: action for row in events
               if row["kind"] in ("action.rejected", "action.terminal", "action.unknown", "action.reconciled")
               for action in row["details"]["actions"]}
    actions = list(actions.values())
    finished = sum(a["state"] == "finished" for a in actions)
    observed_models = sorted({unit["receipt"]["model"] for unit in terminal_units
                              if unit["receipt"].get("model")})
    failures = []
    if not events:
        status = "NOT_RUN"
    else:
        if len(opens) != 1 or len(closes) > 1 or len(stops) > 1:
            failures.append("ambiguous_runtime_boundaries")
        if stop is not None:
            if stop.get("pending") != []:
                failures.append("unsettled_calls")
            if closes and stops[0]["elapsed_ms"] < closes[0]["elapsed_ms"]:
                failures.append("stop_precedes_owner_closure")
        if elapsed is not None and elapsed < 0:
            failures.append("invalid_elapsed_time")
        if any(action["state"] == "unknown" for action in actions):
            failures.append("unconfirmed_tool_effect")
        blocked = False
        for event in events:
            if event["kind"] == "runtime.control" and event["details"].get("role") is None:
                blocked = True
            elif blocked and event["kind"] in ACTIVITY_STARTS:
                failures.append("activity_after_global_control")
                break
        if failures:
            status = "FAIL"
        elif stop is None or elapsed is None or elapsed < WINDOW_MS:
            status = "PARTIAL"
        else:
            status = "WINDOW_VERIFIED"
    return dict(signed_window=status, owner_elapsed_ms=elapsed, activity_starts=attempts,
                terminal_model_receipts=len(terminal_units), observed_model_labels=observed_models,
                model_input_presentations=len(grouped.get("input.presented", [])),
                finished_actions=finished, verified_network_readbacks=sum(
                    len(action.get("verified_readback_refs", [])) for action in actions),
                observed_concern_changes=sum(len(row["details"]["elected"]) + len(row["details"]["retired"])
                                             for kind in ("workspace.selected", "workspace.broadcast")
                                             for row in grouped.get(kind, [])),
                external_model_identity="NOT_VERIFIED", failures=failures)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--control", required=True, type=Path)
    parser.add_argument("--grant", required=True)
    args = parser.parse_args()
    result = audit(Control(args.control), args.grant)
    print(json.dumps(result, indent=2, sort_keys=True))
    return int(result["signed_window"] != "WINDOW_VERIFIED")


if __name__ == "__main__":
    raise SystemExit(main())
