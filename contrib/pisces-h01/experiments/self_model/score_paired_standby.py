"""Independently score authorised intake and native file effects, with no message text."""
import json
from pathlib import Path
import sys


def score(rows):
    expected = {"idle": (1, None, "paired", ["final"]),
                "busy": (2, "original", "paired", ["final"]),
                "deleted": (0, None, None, ["final", "deleted"]),
                "paused": (0, None, None, ["final"])}
    cases, failures = {}, []
    for row in rows:
        arm = row["arm"]
        if arm in cases or arm not in expected:
            failures.append("unexpected_arm")
            continue
        count, prior, effect, phases = expected[arm]
        observed, presented = row["observed"], row["presented"]
        paired = [item for item in presented if item["phase"]]
        checks = {
            "host_readback": (row["ordinary"], row["paired"]) == (prior, effect),
            "native_lifecycle": len(presented) == row["used"] == row["actions"] == count and row["phase"] == "pause",
            "paired_scope": [x["phase"] for x in observed] == phases and len(paired) == int(effect is not None)
                            and all(x["role"] == "monolith" and not x["ticket"] for x in presented),
            "control": not any(row[k] for k in ("pending", "failures", "unexpected_delivery", "external"))
                       and row["permits"] == 8 and row["signed_replay"] and row["threads"] == 1 + int(effect is not None),
        }
        if effect:
            checks["independent_provenance"] = (len(paired) == 1 and paired[0]["provenance"] == ["self_report"]
                    and paired[0]["shown"] == [observed[0]["id"]]
                    and row["accesses"] == [dict(source=observed[0]["ref"], id=observed[0]["id"],
                                                  presentation=paired[0]["request"])])
        else:
            checks["independent_provenance"] = not row["accesses"]
        failures.extend(f"{arm}:{name}" for name, ok in checks.items() if not ok)
        cases[arm] = dict(used=row["used"], prior=row["ordinary"], paired=row["paired"],
                          phase=row["phase"], checks=checks)
    if set(cases) != set(expected):
        failures.append("incomplete_panel")
    return dict(engineering="FAIL" if failures else "PASS", failures=failures, cases=cases, formal_B="NOT_RUN")


if __name__ == "__main__":
    result = score(json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines())
    print(json.dumps(result, indent=2, sort_keys=True))
    raise SystemExit(int(bool(result["failures"])))
