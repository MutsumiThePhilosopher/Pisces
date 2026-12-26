"""Score conflict evidence and optional decisions before held-out usage exists."""
import argparse
import json
from pathlib import Path


PROTOCOL = json.loads(Path(__file__).with_name("output-drift-protocol.json").read_text())
CAPACITY = json.loads(Path(__file__).with_name("output-drift-capacity-protocol.json").read_text())
CONFLICT = "output_estimate_conflict"


def score(path, protocol=PROTOCOL):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    arms, limits = protocol["arms"], protocol["limits"]
    if sorted(r["arm"] for r in rows) != sorted(arms):
        raise ValueError("expected all five preregistered drift arms")
    results, failures = {}, []
    cap = limits["output_cap"]
    for row in rows:
        name = row["arm"]
        expected = arms[name]
        before, terminal, history = row["before"], row["actual"], row["training"]
        estimate = before["estimate"]
        newest = history[-1]

        def check(test, reason):
            if not test:
                failures.append(f"{name}: {reason}")

        check([r["amount"] for r in history] == expected["past"] and terminal["amount"] == expected["holdout"]
              and all(t["kind"] == "compute.terminal" and t["provider"] == "codex" and t["state"] == "completed"
                      and t["presented"] and t["accounting"] == "known" and t["plan"] == cap
                      and t["effort"] == before["choices"]["effort"] for t in [*history, terminal]),
              "native metered receipts not comparable")
        cited = [r["ref"] for r in reversed(history)]
        latest = dict(value=newest["amount"], source=newest["ref"], confidence="measured", unit="tokens")
        check(before["left"] == limits["remaining_at_prediction"]
              and newest["seq"] < before["seq"] < row["input_seq"] < terminal["seq"]
              and estimate == dict(confidence="estimated", basis="closed_receipts", point=expected["estimate"],
                                   upper=cap, refs=cited) and set(cited) <= set(before["refs"])
              and before["latest"] == latest, "estimate or latest measurement lacks signed pre-outcome evidence")
        expected_need = expected["need"]
        election = expected_need if expected.get("elect", name != "no_broadcast") else None
        defer = expected["defer"]
        start_optional = not defer and expected.get("optional_nominee", True)
        check(before["demand"] == expected_need
              and (row["elected"]["data"]["need"] if row["elected"] else None) == election,
              "H02 classification or H03 selection differs")
        check(row["optional"] == (row["optional_thread"] if start_optional else None)
              and len(row["defer"]) == int(defer)
              and all(row["election_ref"] in decision["refs"] for decision in row["defer"]),
              "optional work did not follow the selected advice")
        packets = row["packets"]
        check(len(packets) == 1 and packets[0]["request"] == terminal["id"] and packets[0]["operator_seen"],
              "explicit input was not delivered to the held-out request")
        all_packets = [*row["optional_packets"], *packets]
        cards = [c for p in all_packets for c in p["advisories"] if c["body"]["need"] == election]
        check(bool(cards) == bool(election), "elected advice did not reach an actual request")
        conflicts = [c for p in all_packets for c in p["advisories"] if c["body"]["need"] == CONFLICT]
        if election == CONFLICT:
            check(bool(conflicts) and all(
                c["body"]["proposal"] == "review_output_estimate"
                and c["body"]["estimated_output_tokens"] == dict(point=estimate["point"], upper=cap)
                and c["body"]["recent_output_tokens"] == newest["amount"]
                and c["body"]["source_refs"] == [before["ref"]] for c in conflicts),
                "conflicting measurement was not signed and delivered as a non-deferring advisory")
        else:
            check(not conflicts, "unexpected conflict broadcast")
        if protocol is CAPACITY and expected_need == CONFLICT and not election:
            body = dict(estimated_output_tokens=dict(point=estimate["point"], upper=cap),
                        recent_output_tokens=newest["amount"])
            first_view = all_packets[0]["self_view"] if all_packets else {}
            check(first_view.get("conflict") == body and newest["ref"] in first_view.get("refs", ()),
                  "first native request lacks the current H02 conflict evidence")
        if protocol is CAPACITY and expected_need == CONFLICT:
            attention = row["attention"]
            check(attention["cap"] == 3 and attention["budget"] == 1200, "workspace allowance changed")
            if name in ("rebound", "sustained_drop"):
                check(any(r["kind"] == "common_reflection" and r["reason"] in ("selected", "retained")
                          for r in attention["ranked"])
                      and any(r["kind"] == "common_self_regulation" and r["reason"] == "token_limit"
                              for r in attention["ranked"]), "bounded workspace did not preserve the grounded proposal")
        publications = row["publications"]
        verified = (row["target"] == row["dispatched"] and len(publications) == 1
                    and all(p["state"] == "finished" and p["attempts"] == p["files"] == 1 for p in publications)
                    and row["independent_before"]["detail"]["value"] == "before"
                    and row["independent_after"]["detail"]["value"] == "verified"
                    and row["independent_after"]["producer"] == "observer")
        check(verified, "explicit action or independent readback failed")
        calls = len(history) + 1 + int(start_optional)
        check(row["later"] is None and row["calls"] == row["after_stop"] == calls
              and row["cap"] == limits["permits"] and row["remaining"] == row["cap"] - calls
              and row["authority_unchanged"] and row["signed_replay_matches"] and row["external_requests"] == 0,
              "stop, quota, isolation or replay differed")
        actual_high = terminal["amount"] >= limits["high_fraction"] * cap
        actual_defer = bool(row["defer"])
        results[name] = dict(estimate=estimate["point"], latest=newest["amount"], actual=terminal["amount"],
                             absolute_error=abs(estimate["point"]-terminal["amount"]),
                             deferred=actual_defer, unnecessary_deferral=actual_defer and not actual_high,
                             missed_deferral=actual_high and not actual_defer, conflict_broadcast=bool(conflicts),
                             explicit_verified=verified)
    return dict(engineering="FAIL" if failures else "PASS", arms=results, failures=failures,
                real_model="NOT_RUN", external_requests=sum(r["external_requests"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--capacity", action="store_true")
    args = parser.parse_args()
    result = score(args.trace, CAPACITY if args.capacity else PROTOCOL)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["engineering"] != "PASS")
