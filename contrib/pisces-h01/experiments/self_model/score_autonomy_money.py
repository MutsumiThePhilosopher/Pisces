"""Independent integer checks for the frozen autonomy accounting matrix."""
import argparse
import json
from pathlib import Path


def score(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if sorted(row["case"] for row in rows) != ["missing_meter", "outside_hold", "settled"]:
        raise ValueError("expected all three wire cases and the embedded slot counterfactual")
    failures, outcomes = [], {}
    for row in rows:
        case = row["case"]
        known = case == "settled"
        count = 3 if known else 1
        settled = count * row["metered"] if known else 0
        held = 0 if known else row["hold"]

        def check(test, reason):
            if not test:
                failures.append(f"{case}: {reason}")

        check(row["cap"] == row["hold"] + 2*row["metered"]
              and len(row["dispatched"]) == row["outer_rows"] == row["before_denial"] == row["after_denial"] == count
              and row["outer_peak"] == row["hold"] * count and row["approved_slots"] == 180,
              "monetary admission count or peak exposure differs")
        check(row["budget"] == dict(metered_estimate_micro_cny=settled, held_micro_cny=held,
                                    committed_micro_cny=settled+held,
                                    remaining_micro_cny=row["cap"]-settled-held,
                                    unresolved_requests=int(not known)), "metered and held balances differ")
        check(row["reason"] == ("money_limit" if known else "reconciliation_required")
              and row["refusal"] == ("autonomy_money_limit" if known else "autonomy_reconciliation_required"),
              "native stop and outer denial do not preserve the budget boundary")
        if known:
            check(all(x["amount"] == row["metered"] and x["accounting"] == "known" for x in row["dispatched"])
                  and row["slot_only"] == "native_capacity", "outer settlement differs from signed native ledger or capacity is mislabeled")
        check(row["pause"] == "pause" and row["external_requests"] == row["actions"] == 0
              and row["replay"] and row["grant_unchanged"], "stop, isolation, authorization or replay differs")
        outcomes[case] = dict(committed=row["budget"].get("committed_micro_cny"),
                              remaining=row["budget"].get("remaining_micro_cny"),
                              requests=len(row["dispatched"]), reason=row["reason"],
                              denied=row["refusal"], slot_only=row["slot_only"])
    return dict(engineering="FAIL" if failures else "PASS", cases=outcomes, failures=failures,
                external_requests=sum(row["external_requests"] for row in rows), paid_run="NOT_RUN")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    result = score(parser.parse_args().trace)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(result["engineering"] != "PASS")
