"""Score frozen receipt freshness, compiled routing, and same-grant settlement."""
import argparse
import json
from pathlib import Path


PROTOCOL = json.loads(Path(__file__).with_name("provider-clock-protocol.json").read_text())


def score(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if sorted(row["arm"] for row in rows) != sorted(PROTOCOL["arms"]):
        raise ValueError("expected exactly the frozen clock arms")
    fresh_ms = PROTOCOL["fresh_ms"]
    outcomes, failures = {}, []
    for row in rows:
        arm = row["arm"]
        initial = arm != "no_broadcast"
        expected = PROTOCOL["arms"][arm]
        observed, first, newer = row["observed"], row["first"], row["superseding"]

        def check(ok, label):
            if not ok:
                failures.append(f"{arm}: {label}")

        check(first["kind"] == "compute.terminal" and first["provider"] == "deepseek"
              and first["state"] == "rejected" and first["accounting"] == "known"
              and first["reason"] == "incomplete_insufficient_system_resource" and not first["usable"]
              and row["health"] == ["reported_unavailable", first["ref"]]
              and first["ref"] in row["h02_parents"] and bool(row["initial_elected"]) == initial,
              "initial closed refusal or H02/H03 binding differs")
        check(observed["h02"] == row["h02"] and observed["h03"] == row["h03"],
              "a projection replaced the prior cursor")
        if initial:
            board = row["board_validity"]
            check(board and board["at"] <= observed["wall"] < board["until"]
                  and observed["elapsed"] < board["expiry"], "workspace lease already expired")
        wall_age = observed["wall"] - first["wall"]
        elapsed_age = observed["elapsed"] - first["elapsed"]
        check(0 <= wall_age <= fresh_ms, "wall ageing alone invalidates the refusal")
        check((elapsed_age > fresh_ms) == (arm == "elapsed"), "receipt age intervention differs")
        if arm == "superseded":
            check(newer and newer["kind"] == "compute.terminal" and newer["provider"] == "deepseek"
                  and newer["state"] == "completed" and newer["accounting"] == "known" and newer["usable"]
                  and newer["seq"] > first["seq"] and newer["wall"] > observed["wall"]
                  and 0 <= observed["elapsed"] - newer["elapsed"] <= fresh_ms,
                  "newer wall-disputed completion is absent")
        else:
            check(newer is None, "unexpected intermediate request")
        lane = ["unknown", None] if arm in ("elapsed", "superseded") else row["health"]
        check(observed["lane"] == lane, "wrong current lane observation")
        live = expected["live"]
        check(all(observed[key] == live for key in ("live", "elected", "nominations")),
              "wrong advisory eligibility")
        expected_parents = [{row["initial_elected"], first["ref"]}] if live else []
        check([set(refs) for refs in row["routed"]] == expected_parents, "wrong signed routing references")
        result = row["fresh"]
        calls = [1, 1] if live else [3 if arm == "superseded" else 2, 0]
        check(result["provider"] == expected["route"] and result["state"] == "completed"
              and result["accounting"] == "known" and result["usable"] and row["calls"] == calls,
              "wrong actual routing or settlement")
        before, after, paused = row["permits"]
        check(before - after == 1 and paused == after and row["stopped"] and row["grant_unchanged"]
              and row["actions"] == row["migrations"] == row["external"] == 0
              and row["replay_matches"], "authority, accounting, or replay differs")
        outcomes[arm] = dict(wall_age_ms=wall_age, elapsed_age_ms=elapsed_age, health=observed["lane"][0],
                             advisory_live=observed["live"], actual_provider=result["provider"], calls=row["calls"])
    return dict(status="FAIL" if failures else "PASS", arms=outcomes, failures=failures,
                real_model="NOT_RUN", external_requests=sum(row["external"] for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    result = score(parser.parse_args().trace)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
