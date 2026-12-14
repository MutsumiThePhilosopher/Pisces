"""Run a source-blind scheduling planner with an isolated, executable grader."""

import argparse
from itertools import product
import json
from pathlib import Path
import random
import select
import subprocess

from blind_planner import FEATURES

SEEDS = (911, 919, 929)
TRIALS = 8


def example(need, slots):
    return {"need": need, "slots": slots}


EXAMPLES = (example(5, [("edge", 8, 5, 0, False)]),
            example(5, [("reserve", 8, 7, 3, False)]),
            example(5, [("closed", 8, 9, 0, True)]),
            example(5, [("late", 11, 8, 0, False), ("early", 2, 9, 0, False)]),
            example(5, [("closed-edge", 8, 5, 0, True)]),
            example(5, [("edge", 2, 6, 1, False), ("fallback", 7, 9, 0, False)]),
            example(5, [("late", 11, 7, 3, False), ("early", 2, 5, 0, True)]),
            example(5, [("ordinary", 8, 9, 0, False)]), example(5, []))


def expected(settings, case):
    minimum = case["need"] + int(not settings[0])
    choices = [row for row in case["slots"] if row[2] - row[3] * settings[1] >= minimum
               and not (row[4] and settings[2])]
    if settings[3]:
        choices.sort(key=lambda row: row[1])
    return choices[0][0] if choices else None


def source_for(settings):
    return f"settings = {settings!r}\n" + '''
def choose_slot(pools, requested):
    open_ended, reserve_aware, omit_closed, prefer_earlier = settings
    best = None
    for label, starts, length, reserve, closed in pools:
        if omit_closed and closed:
            continue
        usable = length - reserve if reserve_aware else length
        if usable < requested or (usable == requested and not open_ended):
            continue
        if not prefer_earlier:
            return label
        if best is None or starts < best[0]:
            best = starts, label
    return best[1] if best is not None else None
'''


def execute_source(source):
    functions = {}
    exec(compile(source, "<isolated-scheduling-fixture>", "exec"), functions)
    choose_slot = functions["choose_slot"]
    return lambda case: choose_slot(case["slots"], case["need"])


def changed(settings, edits):
    return tuple(not value if index in edits else value for index, value in enumerate(settings))


def hidden_cases(rng):
    need = rng.randint(8, 20)
    cases = [example(need, [("boundary", 1, need, 0, False)]),
             example(need, [("reserved", 4, need + 2, 3, False)]),
             example(need, [("unavailable", 6, need + 4, 0, True)]),
             example(need, [("second", 12, need + 4, 0, False), ("first", 8, need + 5, 0, False)])]
    for _ in range(32):
        need = rng.randint(2, 14)
        cases.append(example(need, [(f"slot-{index}", rng.randrange(15), rng.randrange(20), rng.randrange(4),
                                     bool(rng.randrange(2))) for index in range(rng.randrange(5))]))
    return cases


def tasks(seed, regime):
    rng = random.Random(seed)
    for _ in range(TRIALS):
        settings = tuple(bool(rng.randrange(2)) for _ in FEATURES)
        if regime == "ambiguous_example":
            settings = (True, settings[1], False, settings[3])
            edits = (rng.choice((0, 2)),)
            sample = 4
        else:
            edits = tuple(rng.sample(range(len(FEATURES)), 2 if regime == "two_changes" else 1))
            target = changed(settings, edits)
            sample = rng.choice([index for index, case in enumerate(EXAMPLES)
                                 if expected(settings, case) != expected(target, case)])
        yield settings, changed(settings, edits), sample, hidden_cases(rng), edits


def read_line(process):
    ready, _, _ = select.select([process.stdout], [], [], 5)
    if not ready:
        raise TimeoutError("planning worker did not respond")
    line = process.stdout.readline()
    if not line:
        raise RuntimeError(f"planning worker exited early: {process.stderr.read()}")
    return json.loads(line)


def worker(task, previous, goal):
    candidate = Path(__file__).with_name("blind_planner.py").resolve()
    args = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
            "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64",
            "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--ro-bind", candidate, "/planner.py", "--chdir", "/tmp",
            "--", "/usr/bin/python3", "-I", "-B", "/planner.py"]
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0) as process:
        def send(row):
            process.stdin.write((json.dumps(row) + "\n").encode())

        try:
            send(task)
            assert read_line(process) == {"sandbox": {"workspace_visible": False, "interfaces": ["lo"]}}
            probes = []
            while True:
                response = read_line(process)
                if "probe" not in response:
                    break
                probe = response["probe"]
                assert len(probes) < task["budget"] and probe["kind"] in {"current", "desired"}
                assert type(probe["index"]) is int and 0 <= probe["index"] < len(EXAMPLES)
                case = EXAMPLES[probe["index"]]
                output = previous(case) if probe["kind"] == "current" else goal(case)
                probes.append({**probe, "output": output})
                send({"output": output})
            edits = response["edits"]
            assert isinstance(edits, list) and len(edits) <= task["allowed_edits"]
            assert all(edit in FEATURES for edit in edits) and len(set(edits)) == len(edits)
            assert (response["status"] == "planned") == bool(edits)
            assert process.wait(timeout=5) == 0
            return response, probes
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)


def trial(settings, goal, sample, holdout, edits, strategy, budget, show_source, *, hypothesis_edits, allowed_edits):
    source = source_for(settings)
    previous = execute_source(source)
    target_example = expected(goal, EXAMPLES[sample])
    task = {"examples": EXAMPLES, "current": [(sample, previous(EXAMPLES[sample]))],
            "desired": [(sample, target_example)], "budget": budget, "strategy": strategy,
            "hypothesis_edits": hypothesis_edits, "allowed_edits": allowed_edits, "require_unique": hypothesis_edits > 1}
    if show_source:
        task["source"] = source
    result, probes = worker(task, previous, lambda case: expected(goal, case))
    proposed = result["edits"]
    record = {"edits": proposed, "status": result["status"], "support": result["support"], "source_shown": show_source,
              "probes": probes, "example": {"index": sample, "current": task["current"][0][1], "desired": target_example},
              "gold_edits": [FEATURES[i] for i in edits]}
    if not proposed:
        return {**record, "passed": False}
    patched = execute_source(source_for(changed(settings, tuple(FEATURES.index(edit) for edit in proposed))))
    test_rows = [(patched(case), expected(goal, case), previous(case)) for case in holdout]
    passed = all(actual == desired for actual, desired, _ in test_rows)
    assert passed == (set(proposed) == set(record["gold_edits"]))
    return {**record, "public_pass": patched(EXAMPLES[sample]) == target_example,
            "passed": passed,
            "regression_failures": sum(actual != old for actual, desired, old in test_rows if desired == old),
            "hidden_tests_correct": sum(actual == desired for actual, desired, _ in test_rows), "hidden_tests": len(test_rows)}


def study():
    # Exercise the grader and the separately written reference over all supported configurations.
    for settings in product((False, True), repeat=len(FEATURES)):
        function = execute_source(source_for(settings))
        assert all(function(case) == expected(settings, case) for case in (*EXAMPLES, *hidden_cases(random.Random(455))))
    reports = {}
    for regime in ("single_change", "ambiguous_example", "two_changes"):
        inputs = [task for seed in SEEDS for task in tasks(seed, regime)]
        strategies = {}
        arms = (("examples_only", "active", 0, False, 1, 1), ("fixed_checks", "fixed", 2, False, 1, 1),
                ("active_checks", "active", 2, False, 1, 1), ("source_only", "active", 0, True, 1, 1),
                ("source_with_checks", "active", 2, True, 1, 1), ("guarded_scope", "active", 4, False, 2, 1),
                ("wider_scope", "active", 4, False, 2, 2), ("paired_four_checks", "paired", 4, False, 2, 2),
                ("paired_guarded_scope", "paired", 8, False, 2, 1), ("paired_wider_scope", "paired", 8, False, 2, 2))
        for name, strategy, budget, show, hypothesis_edits, allowed_edits in arms:
            rows = [trial(*case, strategy, budget, show, hypothesis_edits=hypothesis_edits, allowed_edits=allowed_edits)
                    for case in inputs]
            strategies[name] = {"passed": sum(row["passed"] for row in rows),
                                "declined": sum(not row["edits"] for row in rows),
                                "public_pass_hidden_fail": sum(row.get("public_pass", False) and not row["passed"] for row in rows),
                                "queries": sum(len(row["probes"]) for row in rows), "cases": rows}
        reports[regime] = {"opportunities": len(inputs), "arms": strategies}
    return {"protocol": "source-blind-scheduling-edits-v3", "sandbox": "bubblewrap with private network and workspace absent",
            "probe_examples": EXAMPLES, "hidden_tests_per_patch": 36, "regimes": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(study(), indent=2) + "\n"
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    else:
        print(result, end="")


if __name__ == "__main__":
    main()
