"""Check the frozen native opening-to-assessment proof."""
import json
from pathlib import Path
import sys


def score(row):
    expected = {"bound": dict(credited=1, reasons={"missing_case": 17}, result="INCOMPLETE"),
                "missing_proof": dict(credited=0, reasons={"missing_case": 17, "opening_native_binding": 1}, result="INCOMPLETE"),
                "wrong_count": dict(credited=0, reasons={"missing_case": 17, "opening_native_binding": 1}, result="INCOMPLETE"),
                "opening_omitted": dict(credited=0, reasons={"missing_case": 17, "opening_trace_presentation": 1}, result="INCOMPLETE")}
    failures = [name for name,value in expected.items() if row["checks"][name] != value]
    if row["events"] != 2 or row["external_requests"] or row["external_messages"]:
        failures.append("scope")
    if set(row["misbindings"]) != {"wrong_digest", "wrong_order", "other_grant"}:
        failures.append("misbinding")
    return dict(row, engineering="FAIL" if failures else "PASS", failures=failures)


if __name__ == "__main__":
    result = score(json.loads(Path(sys.argv[1]).read_text()))
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(int(bool(result["failures"])))
