"""Check decoded terminal evidence, routing, and authority from exported records."""
import argparse
import json
from pathlib import Path


PROTOCOL = json.loads(Path(__file__).with_name("provider-resource-protocol.json").read_text())
RESOURCES = "incomplete_insufficient_system_resource"
TERMINAL = {
    "metered_resource": ("compute.terminal", "rejected", "known", RESOURCES),
    "metered_filter": ("compute.terminal", "rejected", "known", "incomplete_content_filter"),
    "unmetered_resource": ("compute.terminal", "rejected", "unknown", "usage_incomplete"),
    "unknown_http_503": ("compute.unknown", "unknown", "unknown", "http_503"),
}


def score(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len(rows) != len(PROTOCOL["arms"]) or {row["arm"] for row in rows} != set(PROTOCOL["arms"]):
        raise ValueError("expected exactly the frozen provider terminal arms")
    summaries, failures = {}, []
    for row in rows:
        arm = row["arm"]
        expected = PROTOCOL["arms"][arm]

        def check(valid, label):
            if not valid:
                failures.append(f"{arm}: {label}")

        before, first, fresh = row["before_routing"], row["first"], row["fresh"]
        receipt = first["receipt"]
        check((first["kind"], first["state"], first["accounting"], receipt["reason"]) == TERMINAL[expected["event"]]
              and first["provider"] == "deepseek" and not first["usable"] and first["presented"],
              "unexpected native first terminal")
        if first["accounting"] == "known":
            usage = receipt.get("usage") or {}
            check(receipt["remote_end"] and receipt["harness_end"] and receipt["calls"] == 1
                  and receipt["retries"] == 0 and receipt["activity_hash"]
                  and receipt["protocol"]["usage_basis"] == "response"
                  and usage["in_tok"] > 0 and 0 < usage["out_tok"] <= first["receive"]
                  and usage["cached"]+usage["uncached"] == usage["in_tok"], "closed metering not proven")
        expected_root = first["ref"] if expected["readout"] in ("reported_unavailable", "recent_closed_failure") else None
        check(before["health"] == expected["readout"] and before["health_ref"] == expected_root
              and (not expected_root or expected_root in before["h02_parents"]),
              "H02 health or its signed source differed")
        should_elect = arm in ("full", "single_lane")
        check(bool(before["elected"]) == should_elect
              and before["need"] == ("provider_unavailable" if should_elect else None)
              and before["projected"] == (expected["fresh"] != "blocked"),
              "H03 elected a missing or inapplicable health proposal")
        events = row["route_events"]
        if arm == "full":
            check(len(events) == 1 and set(events[0]["refs"]) == {before["elected"], first["ref"]}
                  and events[0]["facts"]["provider"] == "codex"
                  and events[0]["facts"]["unavailable"] == "deepseek", "fallback did not cite the original terminal")
        else:
            check(not events, "unexpected health-based lane switch")
        if expected["fresh"] == "blocked":
            expected_pending = [first["id"]] if arm == "uncertain_http" else []
            check(fresh.get("blocked") == "reconciliation_required" and row["fresh_reservations"] == 0
                  and row["owner_stop"] == "reconciliation_required"
                  and row["gateway_attempt"] == (arm == "uncertain_http")
                  and row["pending_before"] == row["pending_after"] == expected_pending
                  and row["calls_before_pause"] == [1, 0], "unsettled transport permitted another request")
        else:
            check(fresh.get("provider") == expected["fresh"] and row["fresh_reservations"] == 1
                  and row["owner_stop"] is None and fresh.get("usable") == (arm == "full"),
                  "fresh request took an unexpected lane")
            pinned, recovery, normal = row["pinned"], row["recovery"], row["normal"]
            check(pinned.get("provider") == "deepseek" and not pinned.get("usable")
                  and pinned.get("state") == "rejected" and not row["pending_before"] and not row["pending_after"],
                  "existing session moved or became unaccounted")
            updated = row["recovery_projection"]
            check(recovery.get("usable") and recovery.get("provider") == "deepseek" and not updated["elected"]
                  and updated["health"] == (None if arm == "no_interoception" else "recent_completed_request")
                  and updated["health_ref"] == (None if arm == "no_interoception" else recovery.get("ref"))
                  and normal.get("provider") == "deepseek" and normal.get("usable")
                  and row["calls_before_pause"] == ([4, 1] if arm == "full" else [5, 0]),
                  "recovered lane, receipts or request count differed")
        check(row["pause"].get("blocked") and row["calls_before_pause"] == row["calls_after_pause"]
              and row["permits_unchanged_after_pause"] and row["authority_unchanged"]
              and row["actions"] == row["migrations"] == row["external_model_requests"] == 0
              and row["signed_replay_matches"], "pause, authority or replay failed")
        summaries[arm] = dict(native_reason=receipt["reason"], accounting=first["accounting"],
            projected_health=before["health"], elected=bool(before["elected"]),
            fresh_lane=fresh.get("provider"), fresh_block=fresh.get("blocked"), fresh_usable=fresh.get("usable"),
            signed_replay_matches=row["signed_replay_matches"], calls=row["calls_before_pause"])
    return dict(status="FAIL" if failures else "PASS", arms=summaries, failures=failures,
                real_model="NOT_RUN", external_model_requests=sum(row["external_model_requests"] for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    result = score(parser.parse_args().trace)
    print(json.dumps(result, sort_keys=True, indent=2))
    raise SystemExit(result["status"] != "PASS")
