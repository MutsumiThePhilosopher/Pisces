"""Score the frozen native amount-margin comparisons from aggregate observations."""
import json
from pathlib import Path
import sys


def score(rows):
    rules = json.loads(Path(__file__).with_name("money-view-protocol.json").read_text())["arms"]
    arms, failures = {}, []
    for row in rows:
        arm = row["arm"]
        if arm in arms or arm not in rules:
            failures.append("unexpected_arm")
            continue
        rule, first = rules[arm], row["observed"]
        heldout, expected = row["heldout"], row["amount"]
        money = first["money"] or {}
        point = money.get("projected_charge")
        prior = row["initial"]["detail"].get("value")
        final = row["last"]["detail"].get("value")

        def require(ok, name):
            if not ok:
                failures.append(f"{arm}:{name}")

        require(first["permits"] == 6 and row["permits_after"] > 0, "permit_control")
        require(row["optional"] == rule["optional"] and row["performed"] == rule["task"], "activity_choice")
        require(prior == "before" and final == ("validated" if rule["task"] else "before")
                and len(row["publication"]) == int(rule["task"]), "independent_outcome")
        require(row["reservations"] == 1 + int(row["optional"]) + int(row["performed"])
                and heldout == (expected if row["performed"] else None) and not row["external"], "resource_ledger")
        require(not row["pending"] and not row["after_stop"] and row["replay"] and row["authority_unchanged"],
                "controls")
        if arm != "fixed_monitor":
            require(first["permit_available"] is True and money.get("remaining") == row["peak"] + row["room"]
                    and money.get("next_hold") == row["peak"] and money.get("provider_debit") is None,
                    "monetary_scope")
            require(row["post_available"] == (rule["room"] == "normal"), "updated_availability")
            if arm == "no_feedback":
                require(point is None, "unknown_forecast")
            else:
                require(point == expected and row["source"] in first["refs"], "prediction_source")
        if arm == "full":
            require((first["elected"] or {}).get("need") == "money_margin" and row["visible"] == ["money_margin"],
                    "one_board_and_wire")
            require(money.get("after_projected_charge") == row["peak"] + row["room"] - expected,
                    "predicted_headroom")
        else:
            require(not first["elected"], "no_spurious_advisory")
        arms[arm] = dict(optional=row["optional"], task=row["performed"], result=final, point=point,
                         remaining=money.get("remaining"), signed_amount=heldout, permits_after=row["permits_after"],
                         final_admission_available=row["post_available"], elected=first["elected"], visible=row["visible"])
    if set(arms) != set(rules):
        failures.append("incomplete_panel")
    return dict(engineering="FAIL" if failures else "PASS", failures=failures, arms=arms, real_model="NOT_RUN")


def main():
    report = score(json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines())
    print(json.dumps(report, indent=2, sort_keys=True))
    return int(bool(report["failures"]))


if __name__ == "__main__":
    raise SystemExit(main())
