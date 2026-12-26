"""Score signed owner review independent of receipt and runtime control."""
import argparse
import json
from pathlib import Path


PROTOCOL = json.loads(Path(__file__).with_name("operator-review-protocol.json").read_text())


def score(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    cases = PROTOCOL["cases"]
    if sorted(row["case"] for row in rows) != sorted(cases):
        raise ValueError("expected all five frozen operator-review cases")
    failures, results = [], {}
    for row in rows:
        case = row["case"]
        expected = cases[case]
        unit, close = row["unit"], row["closure"]
        facts, observed = close["facts"], row["observed"]

        def check(test, message):
            if not test:
                failures.append(f"{case}: {message}")

        check(unit["state"] == expected["receipt"] and unit["accounting"] == expected["accounting"]
              and unit["kind"] == ("compute.unknown" if case == "transport_unknown" else "compute.terminal")
              and row["transport_pending"] == int(case == "transport_unknown"), "unexpected native terminal")
        check(row["phase"] == facts["reason"] == expected["phase"] and facts["initial_reason"] == expected["initial"]
              and facts["control_reason"] == ("force" if case == "operator_force" else None)
              and len(row["control_refs"]) == int(case == "operator_force"), "closure precedence differs")
        should_review = expected["review"]
        claim = {"kind": "reconcile_unsettled_receipts", "counts": {"unit": 1}, "linked": 1} if should_review else None
        check(row["reconciliation"] == facts["blocked"] == should_review
              and facts.get("operator_review") == claim
              and (unit["ref"] in close["refs"]) == should_review, "missing or spurious operator review evidence")
        check(observed["ref"] == close["ref"] and observed["refs"] == close["refs"]
              and observed["details"]["blocked"] == should_review
              and observed["details"].get("operator_review") == claim, "read-only observer differs from the signed closure")
        check(row["attempts"] == row["returned"] == row["calls"] == row["usage"] == 1
              and row["authority_unchanged"] and row["parent_is_current"] and row["later_request_rejected"]
              and row["effects"] == row["correspondence"] == row["external_requests"] == 0
              and facts["automatic_resume"] is False and row["signed_replay_matches"], "extra work, authority drift or replay mismatch")
        results[case] = dict(phase=row["phase"], terminal=unit["state"], accounting=unit["accounting"],
                             transport_pending=row["transport_pending"], blocked=facts["blocked"],
                             review=bool(facts.get("operator_review")), owner_links_receipt=unit["ref"] in close["refs"])
    return dict(status="FAIL" if failures else "PASS", cases=results, failures=failures,
                external_requests=sum(row["external_requests"] for row in rows), real_model="NOT_RUN")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    result = score(parser.parse_args().trace)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
