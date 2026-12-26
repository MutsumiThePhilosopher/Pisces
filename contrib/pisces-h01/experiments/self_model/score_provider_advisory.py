"""Check current broadcast eligibility against fixed terminal interventions."""
import argparse
import json
from pathlib import Path


PROTOCOL = json.loads(Path(__file__).with_name("provider-advisory-protocol.json").read_text())


def score(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    arms = PROTOCOL["arms"]
    if sorted(row["arm"] for row in rows) != sorted(arms):
        raise ValueError("expected exactly the four frozen advisory arms")
    failures, outcomes = [], {}
    for row in rows:
        arm = row["arm"]
        expected = arms[arm]
        after, first, later = row["after"], row["first"], row["later_success"]

        def check(test, message):
            if not test:
                failures.append(f"{arm}: {message}")

        check(first["state"] == "rejected" and first["accounting"] == "known"
              and first["reason"] == "incomplete_insufficient_system_resource"
              and row["h02_health"] == "reported_unavailable" and row["h02_health_ref"] == first["ref"]
              and first["ref"] in row["h02_parents"]
              and bool(row["first_elected"]) == expected["before"], "initial signed evidence differs")
        check(after["historical_cursor"] == row["h02"] and after["board_cursor"] == row["board_cursor"],
              "an intervening projection hid the race")
        if arm == "expired":
            check(row["terminal_at"] + PROTOCOL["clock"]["fresh_ms"] < after["now"] < row["board_until"],
                  "terminal age was not isolated from workspace expiry")
        if arm == "recovered":
            check(later and later["state"] == "completed" and later["usable"] and later["accounting"] == "known"
                  and later["provider"] == "deepseek", "no independently completed recovery request")
        else:
            check(later is None, "unexpected intermediate recovery request")
        for name in ("old_alive", "elected", "nominations"):
            check(after[name] == expected["after"], f"unexpected {name} after intervention")
        displayed, expected_broadcasts = row["broadcasts"], []
        if expected["after"]:
            remaining = row["initial_remaining"]
            body = dict(need="provider_unavailable", proposal="prefer_feasible_fresh_lane", provider="deepseek",
                        observed_remaining=remaining, forecast_after_one_admission=remaining-1)
            expected_broadcasts.append(dict(ref=row["first_elected"], data=body))
        check(displayed == expected_broadcasts, "unexpected provider advisory in the actual request")
        calls = [2 if arm == "recovered" else 1, 1]
        check(row["actual"]["provider"] == "codex" and row["actual"]["usable"] and row["pause_rejected"]
              and row["fixture_calls"] == calls and row["usage"] == sum(calls) and row["grant_unchanged"]
              and row["actions"] == row["migrations"] == row["external_requests"] == 0
              and row["signed_replay_matches"], "normal dispatch, pause, accounting or replay differs")
        outcomes[arm] = dict(after_live=after["old_alive"], new_nominations=after["nominations"],
                             actual_broadcasts=len(displayed), calls=row["fixture_calls"])
    return dict(status="FAIL" if failures else "PASS", arms=outcomes, failures=failures,
                real_model="NOT_RUN", external_requests=sum(row["external_requests"] for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    result = score(parser.parse_args().trace)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
