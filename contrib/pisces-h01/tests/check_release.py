"""Link a fixed, offline unittest report to the tested sources and the acceptance tables."""
import argparse
import ast
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parents[1]
DATA = BASE / "migration"
PATHS = ("bin", "thinkers", "tests", "contrib/pisces-h01/admin", "contrib/pisces-h01/bin",
         "contrib/pisces-h01/deploy", "contrib/pisces-h01/monitor", "contrib/pisces-h01/pisces_h01",
         "contrib/pisces-h01/sandbox", "contrib/pisces-h01/tests", "contrib/pisces-h01/thinkers")
PATTERN = r"(?<![a-zA-Z0-9])[TMCDG][0-9]{2}(?=_|$)"
GATES = {"compatibility", "count", "evidence", "parse", "scan", "shellcheck", "trials", "trials2"}


def check(condition, label):
    if not condition:
        raise ValueError(label)


def digest(data):
    return sha256(data).hexdigest()


def source_fingerprint(root):
    """Include relative names, execute bits and bytes. Exclude only this reporter and Python caches."""
    rows = {}
    for folder in PATHS:
        directory = root / folder
        check(directory.is_dir() and directory.resolve() == directory, "source_root")
        for path in directory.rglob("*"):
            key = path.relative_to(root)
            if "__pycache__" in key.parts or path.suffix == ".pyc" or str(key) == (
                    "contrib/pisces-h01/tests/check_release.py"):
                continue
            check(not path.is_symlink(), "unexpected_link")
            if path.is_dir():
                continue
            check(path.is_file(), "unexpected_type")
            rows[str(key)] = [bool(path.stat().st_mode & 0o111), digest(path.read_bytes())]
    return digest(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode())


def test_sources():
    result = {}
    for filename in sorted((BASE / "tests").glob("test_*.py")):
        for cls in ast.parse(filename.read_bytes()).body:
            if not isinstance(cls, ast.ClassDef):
                continue
            for method in cls.body:
                if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)) and method.name.startswith("test_"):
                    name = ".".join((filename.stem, cls.name, method.name))
                    check(name not in result, "duplicate_test")
                    result[name] = f"tests/{filename.name}#L{method.lineno}"
    return result


def read(name):
    path = DATA / name
    check(path.resolve() == path and path.parent == DATA, "wrong_path")
    return json.loads(path.read_bytes())


def classify(names):
    by_case = defaultdict(list)
    for name in sorted(names):
        for code in sorted(set(re.findall(PATTERN, name.split(".")[-1]))):
            by_case[code].append(name)
    expected = {f"{prefix}{n:02}" for prefix, maximum in
                (("T", 12), ("C", 18), ("M", 14), ("G", 7), ("D", 7)) for n in range(1, maximum + 1)}
    check(set(by_case) == expected, "case_coverage")
    tables = (BASE / "docs/dual-verification.md").read_text()
    details = re.findall(r"^\| ([CMGD]\d{2}) \| ([A-Z_]+) \|", tables, re.M)
    status = dict(details)
    check(len(details) == len(status) and set(status) == {
          key for key in expected if not key.startswith("T")} | {"D08"}, "case_table")
    check(all(status[f"G{i:02}"] == "PARTIAL" for i in range(1, 8)) and
          status["D07"] == "PARTIAL" and status["D08"] == "NOT_RUN", "online_boundary")
    return by_case, status


def unpack(text):
    """Read each unittest verdict separately from a command's intervening JSON diagnostics."""
    pattern = (r"^test_\S+ \(([^()\n]+)\)(?:\n[^\n]+)? \.\.\. "
               r"((?:\{[^\n]*\}\n)*)(ok|FAIL|ERROR|skipped .*)$")
    records = re.findall(pattern, text, re.M)
    rows = {name: status for name, body, status in records}
    if len(rows) != len(records):
        raise ValueError("duplicate_verdict")
    emitted = {}
    for name, body, status in records:
        for line in body.splitlines():
            record = json.loads(line)
            if (not isinstance(record, dict) or set(record) != {"ok", "category", "automatic_resume"}
                    or record["ok"] is not False or record["automatic_resume"] is not False
                    or not re.fullmatch(r"[A-Za-z0-9_]{1,64}", record["category"])):
                raise ValueError("unexpected_control_output")
            emitted.setdefault(name, []).append(record)
    return rows, emitted


def parse_log(path, *, details=False):
    text = path.read_text()
    summaries = re.findall(r"^Ran (\d+) tests? in ([0-9.]+)s$", text, re.M)
    rows, diagnostics = unpack(text)
    check(len(summaries) == 1 and len(rows) == int(summaries[0][0]), "incomplete_log")
    check(re.search(r"^Ran \d+ tests? in [0-9.]+s\n\nOK$", text, re.M) is not None
          and not re.search(r"^(?:FAIL(?:ED)?|ERROR)\b", text, re.M)
          and all(v == "ok" for v in rows.values()), "local_failure")
    return (rows, diagnostics) if details else rows


def interleaving():
    import runpy
    study = read("active-pair.json")
    path = BASE / "experiments/check-active-pair"
    check(not path.is_symlink() and digest(path.read_bytes()) == study["entry_sha256"], "study_runner")
    verify_arm = runpy.run_path(str(path))["verify"]
    check(study["schema"] == "pisces.interleaving.matrix/1" and study["billing"] is None and
          not study["semantics_verified"] and study["delivered"] == study["new_network_calls"] == 0,
          "study_scope")
    small, large = study["runs"]
    check([r["result"]["receive"] for r in (small, large)] == [4096, 15000], "study_levels")
    elapsed = defaultdict(list)
    for record in (small, large):
        run = record["result"]
        check(record["exit"] == 0 and record["source_commit"] == read("m23-suite.json")["commit"] and
              record["start_utc"] < record["end_utc"], "study_outcome")
        check(run["seed"] == small["result"]["seed"], "study_order")
        verify_arm(run)
        for arm in run["arms"]:
            t = arm["observed_ms"]
            elapsed["receipt_to_post_ms"].append(t["reply"] - t["received"])
            elapsed["tool_to_next_call_ms"].append(t["flash_resumed"] - t["end_tool"])
    check([r["action_value_sha256"] for r in small["result"]["arms"]] ==
          [r["action_value_sha256"] for r in large["result"]["arms"]], "same_material")
    return {label: [min(times), max(times)] for label, times in elapsed.items()}


def verify(meta, suite, case=None, log=None):
    check(meta["schema"] == "pisces.release.offline/1" and not meta["live_calls"] and
          not meta["delivered_messages"] and not meta["real_behavior_verified"], "scope")
    check(meta["paired_experiment_sha256"] == digest((DATA / "active-pair.json").read_bytes()),
          "study_file")
    check(meta["source_sha256"] == source_fingerprint(ROOT), "source_changed")
    gates = meta["gates"]
    check(suite["commit"] == gates["commit"] and suite["tree"] == gates["tree"] and
          re.fullmatch("[a-f0-9]{40}", suite["commit"]) and
          meta["suite_sha256"] == digest((DATA / "m23-suite.json").read_bytes()), "revision")
    check(gates["codes"] == dict.fromkeys(GATES, 0) and set(gates["logs"]) == GATES and
          not gates["whitespace_errors"] and gates["loc"] <= gates["limit"] == 12500, "gates")
    check(meta["upstream"] == "5948e8eb9f56a50a0db58ffb427a06090552fd47" and
          meta["baseline_tree"] == "3912e83fb625f68e16b09b8b9a82ebc61504fdec" and
          meta["manifest_sha256"] == "a935195e376e91bda5d7676bac669ce0361870aa7dca6918f20a39e97d729f87"
          and meta["native_paths_verified_unchanged"] and
          read("native-ubuntu20.json")["sha"] == meta["native_base"], "native_base")
    findings = [row for row in meta["earlier"] if row["exceptions"]]
    check(findings and all(row["exit"] != 0 and
          len(row["exceptions"]) == row["run"] - row["passed"] for row in findings), "counterexamples")
    names = test_sources()
    check(not suite["exit"] and not suite["exceptions"] and
          suite["passed"] == suite["run"] == len(names) and suite["tests"] == dict.fromkeys(names, "ok"),
          "suite_changed")
    reports = {"archive": suite["diagnostics"]}
    if log:
        rows, reports["local"] = parse_log(log, details=True)
        check(rows == suite["tests"], "local_test_set")
    ids, status = classify(names)
    result = dict(ok=True, commit=suite["commit"], tests=len(names), archived_failed_runs=len(findings),
                  source_verified=True, live_calls=0, local_log_compared=bool(log),
                  control_diagnostics=reports,
                  simulated_ranges=interleaving(),
                  real_behavior_verified=False)
    if case:
        check(case in ids or case == "D08", "unknown_case")
        result.update(case=case, scope=status.get(case, "OFFLINE_TESTS_ONLY"),
                      offline_tests={key: names[key] for key in ids.get(case, [])})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", help="List matching offline methods, e.g. C15, G02, D08 or T08")
    parser.add_argument("--compare", type=Path, help="Compare the complete local unittest -v output")
    opts = parser.parse_args()
    print(json.dumps(verify(read("checks23.json"), read("m23-suite.json"), opts.case, opts.compare),
                     sort_keys=True))
