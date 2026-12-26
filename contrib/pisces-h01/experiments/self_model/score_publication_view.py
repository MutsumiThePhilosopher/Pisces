"""Score provider-bound H02 publication visibility without applying effects."""
import argparse
import json
from pathlib import Path


def score(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != 2 or {row["arm"] for row in rows} != {"full", "no_interoception"}:
        raise ValueError("expected the two frozen publication-view arms")
    failures, results = [], {}
    for row in rows:
        arm = row["arm"]
        full = arm == "full"

        def check(valid, label):
            if not valid:
                failures.append(f"{arm}: {label}")

        initial, primary, refresh, other = (row[name] for name in ("initial", "primary", "numeric_refresh", "other"))
        responder, after_stop = row["responder"], row["responder_after_stop"]
        carried = row["carried"]
        expected = dict(kind="verified_broker_publication", files=1, directories=0, receipt=row["receipt"])
        check(all(r["valid"] and r["part"] and r["view"] and r["authority"] is None
                  for r in (initial, primary, refresh, other, responder, carried))
              and after_stop["valid"] and after_stop["authority"] is None,
              "normal request manifest or observation ancestry was absent")
        check(all(r["role"] == "monolith" and r["thread"] == row["owner_thread"] for r in (initial, primary, refresh, carried))
              and other["role"] == "monolith" and other["thread"] == row["other_thread"]
              and all(r["role"] == "responder" and r["thread"] == row["owner_thread"] for r in (responder, after_stop)),
              "request roles or thread controls differed")
        check(primary["publication"] == refresh["publication"] == carried["publication"] == (expected if full else None)
              and all(r["publication"] is None for r in (initial, other, responder, after_stop)) and row["mixed"] is None,
              "same-thread publication missing or scope leaked")
        check(primary["self_view"] == refresh["self_view"] == carried["self_view"] == other["self_view"] == full
              and not responder["self_view"] and not after_stop["self_view"], "self-model opt-in or responder scope changed")
        check(all(row["written_path"] not in r["serialized_self"] and row["published_sha"] not in r["serialized_self"]
                  and "written" not in r["serialized_self"] for r in (initial, primary, refresh, other, responder, after_stop, carried)),
              "publication projection exported file path, digest or bytes")
        check(row["independently_observed"] and row["probe_link"] is None
              and primary["part"]["refs"] != refresh["part"]["refs"]
              and primary["part"]["lineage"] == refresh["part"]["lineage"] == carried["part"]["lineage"] and row["was_live"],
              "unchanged signed history failed to survive an ordinary tick or attributed an unbound probe")
        check(row["denied"] == "ScopedNativeEntryDeclined" and row["stop_calls_unchanged"]
              and (not full or not row["old_live_after_stop"]),
              "old publication-bearing request survived role revocation")
        check(len(row["actions"]) == 2 and [a for a in row["actions"] if a["published"]] == [
            dict(ref=row["receipt"], state="finished", attempts=1, published=True)]
              and all(a["state"]=="finished" and a["attempts"]==1 for a in row["actions"])
              and row["grant_unchanged"] and row["signed_replay_matches"]
              and row["real_model_calls"] == 0 and row["fixture_calls"] == 2,
              "action duplication, authority change or invalid signed replay")
        results[arm] = dict(own_request_publications=sum(r["publication"] is not None for r in (primary, refresh)),
                           unauthorized_publications=sum(r["publication"] is not None for r in (other, responder, after_stop)),
                           ordinary_tick_kept_lineage=primary["part"]["lineage"]==refresh["part"]["lineage"],
                           actual_request_publication=carried["publication"] is not None,
                           role_revocation_blocked=row["denied"] == "ScopedNativeEntryDeclined",
                           old_part_live_after_revocation=row["old_live_after_stop"],
                           fixture_calls=row["fixture_calls"], real_model_calls=row["real_model_calls"])
    return dict(status="FAIL" if failures else "PASS", failures=failures, arms=results,
                real_model_calls=sum(r["real_model_calls"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = score(args.trace)
    print(json.dumps(result, sort_keys=True, indent=2))
    raise SystemExit(result["status"] != "PASS")
