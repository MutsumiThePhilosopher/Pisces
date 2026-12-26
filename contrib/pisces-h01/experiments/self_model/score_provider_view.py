"""Score H02 provider claims at compilation, reservation and presentation."""
import argparse
import json
from pathlib import Path


PROTOCOL = json.loads(Path(__file__).with_name("provider-view-protocol.json").read_text())


def score(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if sorted(row["arm"] for row in rows) != sorted(PROTOCOL["arms"]):
        raise ValueError("expected exactly the five frozen provider-view arms")
    failures, results = [], {}
    for row in rows:
        arm = row["arm"]
        expected = PROTOCOL["arms"][arm]
        reserved, shown, first = row["reserved"], row["presented"], row["first"]

        def check(ok, label):
            if not ok:
                failures.append(f"{arm}: {label}")

        check(row["refusal_state"] == "rejected" and row["refusal_accounting"] == "known"
              and row["health"] == "reported_unavailable" and row["health_ref"] == row["refusal"]
              and row["refusal"] in row["h02_parents"] and row["h02"] == row["later_h02"],
              "frozen signed health source changed")
        recovered = row["recovered"]
        if arm == "recovered_before_compile":
            check(recovered and recovered["usable"] and recovered["state"] == "completed"
                  and recovered["accounting"] == "known" and row["lane"] == ["recent_completed_request", recovered["ref"]],
                  "independently settled same-lane recovery missing")
        else:
            check(recovered is None, "unexpected recovery input")
            lane = ["reported_unavailable", row["refusal"]] if arm == "steady" else ["unknown", None]
            check(row["lane"] == lane, "native health intervention differs")
        check(len(reserved) == 1 + expected["withdrawn"] and len(shown) == 1
              and all(item["source"] == row["h02"] and item["authority"] is None for item in reserved + shown)
              and all(item["provider"] == "codex" for item in reserved)
              and reserved[0]["health"] == expected["first_snapshot"]
              and shown[0]["health"] == expected["presented"]
              and reserved[-1]["request"] == shown[0]["request"], "wrong compiled or presented provider claim")
        if expected["withdrawn"]:
            check(not first["presented"] and first["transported"] == 0 and first["calls"] == 0
                  and first["state"] == "rejected" and first["accounting"] == "withdrawn"
                  and first["reason"] == "changed_before_send" and reserved[0]["request"] != reserved[-1]["request"],
                  "expired reservation lacked zero-send withdrawal")
        else:
            check(first["presented"] and first["transported"] == 1 and first["state"] == "completed"
                  and first["accounting"] == "known", "lawful first presentation failed to settle")
        wanted_calls = [2 if recovered else 1, 1]
        check(row["observed"] == expected["presented"] and row["observer"] == "observer"
              and row["observation_ref"] and row["actions"] == row["publications"] == 1
              and row["calls"] == wanted_calls and row["permits"] == sum(wanted_calls) + expected["withdrawn"]
              and row["stopped"] and row["grant"] and not row["pending"] and row["replay"]
              and row["external"] == 0, "independent readback, authority or accounting differs")
        results[arm] = dict(compiled=reserved[0]["health"], presented=shown[0]["health"],
                             observed=row["observed"], first_accounting=first["accounting"],
                             first_transport=first["transported"], calls=row["calls"])
    return dict(status="FAIL" if failures else "PASS", arms=results, failures=failures,
                external_models=sum(row["external"] for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    result = score(parser.parse_args().trace)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
