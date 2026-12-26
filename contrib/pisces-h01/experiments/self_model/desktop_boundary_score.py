"""Score the frozen desktop authority panel from JSONL."""
import argparse
import json
from pathlib import Path


def score(protocol, path):
    cases = protocol["scenarios"]
    tape = [json.loads(line) for line in path.read_text().splitlines()]
    failures = []
    if sorted(row["case"] for row in tape) != sorted(cases):
        failures.append({"field": "roster", "observed": [row["case"] for row in tape]})
    for row in tape:
        case = row["case"]
        for field, expected in cases.get(case, {}).items():
            if row.get(field) != expected:
                failures.append(dict(case=case, field=field, expected=expected, observed=row.get(field)))
    return dict(cases=len(tape), failures=failures, formal_cwm="NOT_RUN", real_model="NOT_RUN")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = score(json.loads(args.protocol.read_text()), args.trace)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(int(bool(result["failures"])))
