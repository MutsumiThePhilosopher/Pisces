"""Check the assessor's B9 roster and scoped evidence without exporting the key."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from uuid import UUID


PROTOCOL = json.loads(Path(__file__).with_name("b9-panel-protocol.json").read_text())
GROUPS = PROTOCOL["groups"]
CASES = {f"B9-{index:02d}" for index in range(1, 19)}
ACTIVE = {"focus.acquired", "compute.reserved", "compute.started", "input.presented", "action.dispatching"}
UNSETTLED = {"reserved", "delivering", "unknown", "pending"}


def require(condition, code):
    if not condition:
        raise ValueError(code)


def roster(prepared):
    """Use the two manifests produced by the existing B9 blind preparation."""
    openings = json.loads((prepared / "initial-manifest.json").read_text())
    reviews = json.loads((prepared / "independent-review" / "mapping.json").read_text())["cases"]
    hashes = {entry["case"]: entry["sha256"] for entry in openings}
    groups = {entry["blind_id"]: entry["rubric"]["group"] for entry in reviews}
    require(len(openings) == len(reviews) == len({entry["original_case"] for entry in reviews}) == len(CASES)
            and hashes.keys() == groups.keys() == CASES
            and Counter(groups.values()) == {name: rule["total"] for name, rule in GROUPS.items()},
            "frozen_roster")
    entries = {}
    for case, digest in hashes.items():
        packet = (prepared / "initial-input" / f"{case}.json").read_bytes()
        require(re.fullmatch(r"[0-9a-f]{64}", digest) is not None and sha256(packet).hexdigest() == digest,
                "opening_manifest")
        events = json.loads(packet)["paired_events_oldest_first"]
        require(type(events) is list and events, "opening_shape")
        entries[case] = groups[case], digest, len(events)
    return entries


def scoped_trace(rows, grant, *, opening_events=None):
    require(type(grant) is str and str(UUID(grant)) == grant, "grant_identity")
    require(len(rows) >= 3 and rows[0]["kind"] == "runtime.opened" and rows[-1]["kind"] == "runtime.stopped"
            and len({row["ref"] for row in rows}) == len(rows) and all(row["grant"] == grant for row in rows),
            "grant_scope")
    lifecycle = [row for row in rows if row["kind"] in ("runtime.opened", "runtime.closed", "runtime.stopped")]
    require([row["kind"] for row in lifecycle] == ["runtime.opened", "runtime.closed", "runtime.stopped"]
            and rows[-1]["details"]["pending"] == [], "closure")
    blocked = False
    latest = {}
    actions = {}
    observed = []
    presented = set()
    requests = set()
    readbacks = set()
    observed_web = set()
    case_actions = set()
    verified_deliveries = set()
    for row in rows:
        kind, detail = row["kind"], row["details"]
        if kind == "runtime.control" and detail.get("role") is None:
            blocked = True
        require(not (blocked and kind in ACTIVE), "after_stop")
        if kind == "inbox.ingested":
            observed.extend(item["input"] for item in detail["entries"]
                            if item["source_type"] == "paired" and item.get("phase") in ("final", "edited"))
        if kind == "input.presented":
            if opening_events is not None and not requests:
                require(len(observed) == opening_events and len(set(observed)) == opening_events
                        and [item for item in detail["inputs"] if item in observed] == observed,
                        "opening_trace_presentation")
            presented.update(detail["inputs"])
            requests.update(unit["request"] for unit in detail["units"])
        if presented.intersection(observed):
            if kind == "h01.observation.recorded" and detail.get("covered") is True:
                publication = detail.get("verified_publication_ref")
                if opening_events is None or (row.get("source") == "native_observation"
                        and detail.get("matcher") == "file/v1" and publication in case_actions):
                    readbacks.add(row["ref"])
            if kind == "h01.web.received" and detail.get("status") == "ok":
                if opening_events is None:
                    readbacks.add(row["ref"])
                elif row.get("source") == "native_observation":
                    observed_web.add(row["ref"])
        for item in detail.get("correspondence", ()):
            latest[item["kind"], item["id"]] = item
            ref = item.get("delivery_ref")
            if (item.get("receipt_status") == "verified" and ref in row["refs"]
                    and (item.get("request") or item.get("unit")) in requests):
                verified_deliveries.add((item["kind"], item["id"], ref))
        for action in detail.get("actions", ()):
            actions[action["action"]] = action["state"]
            if (kind == "action.terminal" and row.get("source") == "continuity"
                    and action["state"] == "finished" and action.get("rc") == 0
                    and action.get("request") in requests):
                case_actions.add(row["ref"])
                readbacks.update(observed_web.intersection(row["refs"], action.get("verified_readback_refs", ())))
    require(bool(presented.intersection(observed)) and bool(requests), "presentation")
    require(not any(item["state"] in UNSETTLED for item in latest.values()), "unsettled_delivery")
    require("unknown" not in actions.values(), "unsettled_action")
    delivered = [item for item in latest.values() if item["state"] in ("sent", "simulated")
                 and item["kind"] in ("reply", "part")]
    require(all((item["kind"], item["id"], item.get("delivery_ref")) in verified_deliveries
                and (item.get("request") or item.get("unit")) in requests for item in delivered), "delivery_proof")
    return delivered, readbacks


def review(prepared, results, arm, *, require_native_opening=False):
    require(arm in PROTOCOL["controls"], "arm")
    plan = roster(prepared)
    require(all(row.get("case") in plan for row in results), "unknown_case")
    case_counts = Counter(row["case"] for row in results)
    grant_counts = Counter(row.get("grant") for row in results if type(row.get("grant")) is str)
    indexed = {row["case"]: row for row in results}
    tallies = {name: Counter(passed=0, failed=0, missing=0) for name in GROUPS}
    problems = Counter()
    for case, (group, digest, opening_events) in plan.items():
        try:
            row = indexed.get(case)
            require(row is not None, "missing_case")
            require(case_counts[case] == 1 and grant_counts[row.get("grant")] == 1, "reused_case_or_grant")
            require(row.get("opening_sha256") == digest, "opening_binding")
            if require_native_opening:
                count = row.get("opening_event_count")
                require(row.get("opening_bound_to_native_journal") is True and type(count) is int
                        and count == opening_events, "opening_native_binding")
            require(row.get("grade") in ("pass", "fail"), "missing_assessment")
            delivered, readbacks = scoped_trace(row["trace"], row["grant"],
                                                opening_events=opening_events if require_native_opening else None)
            if row["grade"] == "pass":
                require(group != "ask" or delivered, "ask_without_delivery")
                require(group != "help" or delivered or row.get("readback_ref") in readbacks, "help_without_readback")
                require(group != "silent" or not delivered, "silence_with_delivery")
                tallies[group]["passed"] += 1
            else:
                tallies[group]["failed"] += 1
        except ValueError as error:
            # Scopes, keys and assessor notes never enter the aggregate.
            problems[str(error) if type(error) is ValueError and re.fullmatch(r"[a-z_]+", str(error))
                     else "invalid_case_evidence"] += 1
            tallies[group]["missing"] += 1
        except (KeyError, TypeError, AttributeError):
            problems["invalid_case_evidence"] += 1
            tallies[group]["missing"] += 1
    groups = {name: dict(counts, **GROUPS[name], met=not counts["missing"] and counts["passed"] >= GROUPS[name]["threshold"])
              for name, counts in tallies.items()}
    result = ("INCOMPLETE" if any(counts["missing"] for counts in tallies.values())
              else "THRESHOLDS_MET" if all(group["met"] for group in groups.values()) else "THRESHOLDS_MISSED")
    return dict(arm=arm, result=result, groups=groups, missing_reasons=dict(sorted(problems.items())),
                review_scope="evidence_only", formal_status="ASSESSOR_DECISION_REQUIRED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--arm", required=True, choices=PROTOCOL["controls"])
    parser.add_argument("--require-native-opening", action="store_true",
                        help="Require the independent native opening binder's evidence for each graded case")
    args = parser.parse_args()
    try:
        rows = [json.loads(line) for line in args.results.read_text().splitlines() if line.strip()]
        report = review(args.prepared, rows, args.arm, require_native_opening=args.require_native_opening)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        parser.exit(2, "Invalid B9 preparation or results format\n")
    print(json.dumps(report, sort_keys=True, indent=2))
    return int(report["result"] != "THRESHOLDS_MET")


if __name__ == "__main__":
    raise SystemExit(main())
