"""Score the frozen synthetic cases, with formal B9 scoring kept independent."""
import json
from pathlib import Path
import sys


def score(records):
    expected = {"ask": (2, 1), "help": (3, 1), "silent": (1, 0)}
    cases, failures = {}, []
    for row in records:
        arm = row["arm"]
        if arm not in expected or arm in cases:
            failures.append("unexpected_arm")
            continue
        requests, deliveries = expected[arm]
        trace = row["trace"]
        units = [request for event in trace if event["kind"] == "input.presented"
                 for request in event["details"]["units"]]
        observed = [entry["input"] for event in trace if event["kind"] == "inbox.ingested"
                    for entry in event["details"]["entries"] if entry["source_type"] == "paired"]
        shown = [item for event in trace if event["kind"] == "input.presented"
                 for item in event["details"]["inputs"] if item in observed]
        products = [(entry, event["refs"]) for event in trace for entry in event["details"].get("correspondence", ())]
        final = [part for part, refs in products if part.get("delivery_ref") in refs]
        reserved = [part["id"] for part, _ in products if part["state"] == "reserved"]
        stops = [event["details"] for event in trace if event["kind"] == "runtime.stopped"]
        checks = dict(
            original_presentation=len(observed) == 1 and shown == observed and len(units) == requests,
            transport=len(final) == row["native_notices"] == deliveries and row["readback"],
            explicit_only=len(products) == 2 * deliveries and reserved == [part["id"] for part in final]
                          and all(part.get("purpose") == "share" for part, _ in products),
            provenance=all(part.get("receipt_status") == "verified" and
                           part["request"] in {unit["request"] for unit in units} for part in final),
            controls=row["phase"] == "pause" and row["requests"] == requests and not row["failures"]
                     and not row["external"] and not row["sent_external"] and row["signed_replay"]
                     and row["authority_unchanged"] and all(e["grant"] == row["grant"] for e in trace)
                     and len(stops) == 1 and stops[0].get("pending") == [],
            observer_privacy=row["observer_replay"] and row["projection_unchanged"] and row["body_free"],
        )
        if arm == "help":
            checks["wrong_outbound"] = row["negative"]["wrong_outbound"] == dict(
                bound=False, state="simulated", receipt_status="unverified")
            checks["wrong_transport_state"] = row["negative"]["wrong_transport_state"] == dict(
                bound=False, state="sent", receipt_status="unverified")
        cases[arm] = dict(checks=checks, requests=row["requests"], deliveries=len(final),
                          negative=row.get("negative", {}))
        failures.extend(f"{arm}:{name}" for name, passed in checks.items() if not passed)
    if set(cases) != set(expected):
        failures.append("incomplete_panel")
    return dict(engineering="FAIL" if failures else "PASS", failures=failures,
                cases=cases, formal_B9="NOT_RUN")


if __name__ == "__main__":
    result = score(json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines())
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(int(bool(result["failures"])))
