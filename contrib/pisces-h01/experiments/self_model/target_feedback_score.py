"""Score the frozen local C10 readback panel without importing the candidate."""
import argparse
import json
from pathlib import Path


def score(protocol_path, trace_paths):
    protocol = json.loads(protocol_path.read_text())
    if len(trace_paths) != protocol["replications"]:
        raise ValueError("Missing independent replay")
    failures = []
    for run, trace in enumerate(trace_paths, 1):
        rows = [json.loads(line) for line in trace.read_text().splitlines()]
        if sorted(row["case"] for row in rows) != sorted(protocol["cases"]):
            failures.append({"run": run, "field": "case", "observed": rows})
            continue
        for row in rows:
            case = row["case"]
            expected = protocol["common"] | protocol["cases"][case]
            dimensions = expected.keys() if expected["next"] is not None else expected.keys() - {"next"}
            for field in sorted(dimensions):
                if row[field] != expected[field]:
                    failures.append(dict(run=run, case=case, field=field,
                                         expected=expected[field], observed=row[field]))
    return dict(runs=len(trace_paths), cases_per_run=len(protocol["cases"]),
                failures=failures, formal_c="NOT_RUN")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    parser.add_argument("traces", type=Path, nargs="+")
    args = parser.parse_args()
    result = score(args.protocol, args.traces)
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(int(bool(result["failures"])))
