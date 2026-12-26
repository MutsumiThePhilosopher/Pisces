"""Score isolation of overlapping genuine refusals on a single Journal."""
import argparse
import json
from pathlib import Path


PLAN = json.loads(Path(__file__).with_name("storage-overlap-protocol.json").read_text())


def score(rows):
    expected = PLAN["arms"]
    if sorted(row["arm"] for row in rows) != sorted(expected):
        raise ValueError("incomplete or repeated arm")
    results = {}
    for row in rows:
        armed = expected[row["arm"]]
        receipts = [initial["ref"] if enabled else None for initial, enabled in zip(row["initial"], armed, strict=True)]
        choices = ["compact" if enabled else "ordinary" for enabled in armed]
        results[row["arm"]] = {
            "sources": row["errno"] == [28, 28] and row["protected"] == [True, True]
                       and all(event["reason"] == "storage_exhausted" for event in row["initial"])
                       and row["initial"][0]["ref"] != row["initial"][1]["ref"],
            "scope": row["presented"] == receipts and row["signed_parents"] == armed
                     and row["unrelated"] is None and row["responder"] == [None, None],
            "continuations": row["carried"] == receipts and row["choices"] == choices
                             and row["readback"] == choices and row["publications"] == [1, 1],
            "freshness": row["after_tick"] == [None, receipts[1]] and row["newer_revoked"],
            "bounds": row["same_owner"] and row["replay"] and not row["pending"]
                      and row["after_stop_requests"] == 0 and row["new_model_calls"] == 0,
        }
    return dict(status="PASS" if all(all(result.values()) for result in results.values()) else "FAIL", arms=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = score([json.loads(line) for line in args.trace.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["status"] != "PASS")
