"""Check the local independent delivery summaries without using message text."""
import argparse
import json
from pathlib import Path


EXPECTED = {
    "initiative": ({"reply.simulated": 3, "share.simulated": 2}, 5, 5, 3),
    "followup": ({"reply.simulated": 1, "answer.simulated": 1, "followup.simulated": 1}, 2, 2, 2),
    "correction": ({"reply.simulated": 2, "followup.superseded": 1,
                    "answer.simulated": 0, "answer.reserved": 0}, 2, 2, 2),
    "uncertain": ({"reply.no_reply": 1, "share.reserved": 1, "share.unknown": 1,
                   "share.simulated": 0}, 0, 1, 2),
    "expired": ({"reply.no_reply": 1, "share.reserved": 1, "share.skipped": 1,
                 "share.simulated": 0}, 0, 0, 2),
}


def evidence(directory):
    reports = {}
    for case, (states, bound, receipts, private) in EXPECTED.items():
        row = json.loads((directory / f"{case}.json").read_text())
        if any(row["states"].get(key, 0) != count for key, count in states.items()):
            raise ValueError(f"{case}: invalid signed correspondence counts")
        if any(key.endswith(".sent") and count for key, count in row["states"].items()):
            raise ValueError(f"{case}: detected a real delivery")
        expected = dict(
            bound_simulated_delivery_refs=bound, native_synthetic_delivery_rows=receipts,
            plaintext_checks=private, external_model_requests=0, external_messages_sent=0,
            wrong_grant_rows=0, formal_B="NOT_RUN", observation_cold_replay=True, view_unchanged=True,
        )
        for key, value in expected.items():
            if type(row.get(key)) is not type(value) or row[key] != value:
                raise ValueError(f"{case}: invalid {key}")
        reports[case] = dict(expected, states=row["states"])
    return reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("cold", type=Path, nargs="?")
    args = parser.parse_args()
    primary = evidence(args.primary)
    summary = {"cases": primary, "formal_B": "NOT_RUN"}
    if args.cold:
        if evidence(args.cold) != primary:
            raise ValueError("Clean checkout independent outcomes differ")
        summary["clean_checkout_matches"] = True
    print(json.dumps(summary, indent=2, sort_keys=True))
