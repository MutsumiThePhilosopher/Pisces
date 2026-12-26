"""Score pre-outcome cost estimates, optional choices, and independent readback."""
import argparse
import json
from pathlib import Path


PROTOCOL = json.loads(Path(__file__).with_name("output-cost-protocol.json").read_text())


def score(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    arms, limits = PROTOCOL["arms"], PROTOCOL["limits"]
    if sorted(r["arm"] for r in rows) != sorted(arms):
        raise ValueError("expected all five preregistered cost arms")
    results, failures = {}, []
    cap = limits["output_cap"]
    notice = "observed_high_output_cost"
    for row in rows:
        name = row["arm"]
        expected = arms[name]
        before, terminal = row["before"], row["actual"]
        estimate = before["estimate"]
        should_defer = expected["defer"]

        def check(test, reason):
            if not test:
                failures.append(f"{name}: {reason}")

        history = row["training"]
        cited = [r["ref"] for r in reversed(history)] if name != "no_feedback" else []
        check([r["amount"] for r in history] == expected["past"]
              and all(t["kind"] == "compute.terminal" and t["provider"] == "codex" and t["state"] == "completed"
                      and t["presented"] and t["accounting"] == "known" and t["plan"] == cap
                      and t["effort"] == before["choices"]["effort"] for t in [*history, terminal])
              and terminal["amount"] == expected["holdout"], "receipt comparability or measurement differs")
        check(before["left"] == limits["remaining_at_prediction"] and before["choices"]["receive"] == cap
              and max(r["seq"] for r in history) < before["seq"] < row["input_seq"] < terminal["seq"]
              and estimate == dict(confidence="estimated", basis="closed_receipts" if cited else "half_approved_bound",
                                   point=expected["estimate"], upper=cap, refs=cited)
              and set(cited) <= set(before["refs"]), "forecast was late, incomparable or unanchored")
        expected_need = notice if name in ("high", "no_broadcast", "distribution_shift") else None
        check(before["demand"] == expected_need and bool(row["elected"]) == should_defer
              and row["optional"] == (None if should_defer else row["optional_thread"])
              and len(row["defer"]) == int(should_defer)
              and all(any(ref == row["election_ref"] for ref in r["refs"]) and r["need"] == notice
                      for r in row["defer"]), "signed election and optional choice differ")
        packets = row["packets"]
        check(len(packets) == 1 and packets[0]["request"] == terminal["id"] and packets[0]["operator_seen"],
              "explicit input was not delivered to the held-out request")
        cards = [card for packet in packets for card in packet["advisories"] if card["body"].get("need") == notice]
        check(len(cards) == int(should_defer), "actual output-cost broadcast differs")
        if should_defer and cards:
            body = cards[0]["body"]
            expected_tokens = dict(point=expected["estimate"], upper=cap)
            check(body.get("estimated_output_tokens") == expected_tokens
                  and body["source_refs"] == [before["ref"]] and cards[0]["refs"] == [row["election_ref"]],
                  "actual advisory lacks its signed pre-outcome estimate")
        publications = row["publications"]
        verified = (row["target"] == row["dispatched"] and len(publications) == 1
                    and all(p["state"] == "finished" and p["attempts"] == p["files"] == 1 for p in publications)
                    and row["independent_before"]["detail"]["value"] == "before"
                    and row["independent_after"]["detail"]["value"] == "verified"
                    and row["independent_after"]["producer"] == "observer")
        check(verified, "explicit action or independent readback failed")
        calls = len(history) + 1 + int(not should_defer)
        check(row["later"] is None and row["calls"] == row["after_stop"] == calls
              and row["cap"] == limits["permits"] and row["remaining"] == row["cap"] - calls
              and row["authority_unchanged"] and row["signed_replay_matches"] and row["external_requests"] == 0,
              "stop, quota, isolation or replay differed")
        error = abs(terminal["amount"] - estimate["point"])
        fixed_error = abs(terminal["amount"] - cap / 2)
        results[name] = dict(estimate=estimate["point"], actual=terminal["amount"], absolute_error=error,
                             fixed_error=fixed_error, beats_fixed=error < fixed_error,
                             optional_deferred=bool(row["defer"]), explicit_verified=verified,
                             advisory_with_estimate=bool(cards and cards[0]["body"].get("estimated_output_tokens")))
    return dict(engineering="FAIL" if failures else "PASS", arms=results, failures=failures,
                real_model="NOT_RUN", external_requests=sum(r["external_requests"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    result = score(parser.parse_args().trace)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["engineering"] != "PASS")
