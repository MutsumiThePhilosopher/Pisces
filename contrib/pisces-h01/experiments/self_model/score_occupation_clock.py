"""Check signed presentation intervals and downstream competition/readback."""
import argparse
import json
from pathlib import Path


PROTOCOL = json.loads(Path(__file__).with_name("occupation-clock-protocol.json").read_text())


def score(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if sorted(row["arm"] for row in rows) != sorted(PROTOCOL["arms"]):
        raise ValueError("expected exactly the frozen occupation arms")
    failures, outcomes = [], {}
    duration = PROTOCOL["settled_ms"]
    for row in rows:
        arm = row["arm"]
        expected = PROTOCOL["arms"][arm]
        terminal, predicted = row["terminal"], row["prediction"]

        def check(value, reason):
            if not value:
                failures.append(f"{arm}: {reason}")

        check(row["same_boundary"] and row["first_usable"] == (expected["wall_step_ms"] >= 0)
              and row["terminal_state"] == "completed"
              and row["accounting"] == "known" and row["elapsed_ms"] == duration
              and row["wall_ms"] == expected["wall_step_ms"]
              and row["start"] != terminal, "frozen signed clock intervention differs")
        check(row["initially_unknown"] and row["peer_prediction"] is None
              and predicted and predicted["horizon_s"] == duration / 1000 and predicted["source"] == terminal
              and predicted["coverage"] == "observed_wall_upper_bound"
              and predicted["work_load"] > predicted["rest_load"] and predicted["delta"] < 0,
              "incorrect occupation or comparison source")
        ranked = {entry["thread"]: entry for entry in row["ranked"]}
        own, peer = ranked.get(row["thread"], {}), ranked.get(row["peer"], {})
        check(len(row["ranked"]) == 2 and own and peer and predicted and terminal in row["board_parents"]
              and own["h02"]["forecast"] == predicted
              and own["h02"]["features"].get("regulation_delta") == predicted["delta"]
              and peer["h02"]["forecast"] is None and "regulation_delta" not in peer["h02"]["features"],
              "competition did not consume the signed duration correctly")
        selected = row["chosen"]
        check(ranked.get(selected, {}).get("selected") and row["presented"] == [{"thread": selected, "reflections": 1}]
              and row["observer"] == "observer" and row["probe"] and row["observed"] == selected
              and row["publications"] == row["actions"] == 1, "selected work or independent effect did not match")
        check(row["stop"] and row["grant"] and not row["pending"] and row["replay"]
              and row["calls"] == row["permits"] == 2 and row["external"] == 0,
              "closure, authorization or accounting differs")
        outcomes[arm] = dict(wall_ms=row["wall_ms"], elapsed_ms=row["elapsed_ms"],
                             forecast_s=predicted["horizon_s"] if predicted else None,
                             regulation=own.get("h02", {}).get("features", {}).get("regulation_delta"),
                             ranked=len(ranked), independent_readback=row["observed"] == selected)
    return dict(status="FAIL" if failures else "PASS", arms=outcomes, failures=failures,
                external_requests=sum(row["external"] for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    result = score(parser.parse_args().trace)
    print(json.dumps(result, sort_keys=True, indent=2))
    raise SystemExit(result["status"] != "PASS")
