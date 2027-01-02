"""Reproducible thin slices for source-free listening and action prediction."""

import csv
import json
import os
from pathlib import Path
from random import Random
import subprocess
import sys
from tempfile import TemporaryDirectory

from .evidence import _json
from .headlong_isolated_answer import STATE_BYTES, UNKNOWN, _bounded_state
from .headlong_replay import SOURCE
from .storage import digest, encode


ANSWER = Path(__file__).with_name("headlong_isolated_answer.py")
COLORS = ("amber", "violet", "silver", "copper")
SPOKEN_COLORS = ("琥珀色", "紫罗兰色", "银色", "铜色")
HEARING_ARMS = ("bounded", "zero", "summary", "full")
PLANNING_ARMS = ("bounded", "zero", "frozen", "source")
POSITIONS = (2, 4)


def _answer(request, cwd):
    result = subprocess.run([sys.executable, "-I", "-S", "-B", str(ANSWER)], cwd=cwd,
                            env={name: os.environ[name] for name in ("SystemRoot", "WINDIR") if name in os.environ},
                            input=encode(request), capture_output=True, text=True, encoding="utf-8", timeout=15, check=True)
    return json.loads(result.stdout)


def _hearing_case(length, delay, variant):
    samples = [(f"distractor-{i:03}", COLORS[i % len(COLORS)], None) for i in range(length + delay)]
    probes = (("hall", COLORS[variant], None), ("studio", COLORS[(variant + 1) % 4], None),
              ("platform", COLORS[variant + 2], "hall" if variant == 0 else "studio"))
    for index, row in zip((0, 3, length - 2), probes, strict=True):
        samples[index] = row
    questions = [("fact", "hall", COLORS), ("fact", "platform", COLORS), ("cause", "platform", ("hall", "studio")),
                 ("order", "studio", ("platform",)), ("fact", "absent", COLORS)]
    truth = [samples[0][1], samples[length - 2][1], probes[2][2], "before", UNKNOWN]
    return samples, questions, truth


def _transcript(samples):
    return [f"{i} {topic} reported {value}" + (f" as consequence {cause}" if cause else "")
            for i, (topic, value, cause) in enumerate(samples, start=1)]


def _text_summary(sentences):
    # Recent complete utterances, measured in UTF-8 bytes, on the same physical budget.
    summary = []
    remaining = STATE_BYTES
    for line in reversed(sentences):
        remaining -= len(line.encode("utf-8")) + 1
        if remaining < 0:
            break
        summary.append(line)
    return "\n".join(reversed(summary))


def _audio_values():
    bridge = Path(__file__).resolve().parents[1] / "integrations" / "headlong" / "speak-colors.ps1"
    result = subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-File", str(bridge)],
                            input=encode(SPOKEN_COLORS), capture_output=True, encoding="utf-8", errors="replace", timeout=40)
    if result.returncode:
        raise RuntimeError(f"Windows speech bridge exited {result.returncode}: {result.stderr.strip()}")
    recognized = json.loads(result.stdout)
    labels = dict(zip(SPOKEN_COLORS, COLORS, strict=True))
    return {value: labels.get(recognized.get(word)) for word, value in labels.items()}


def _hearing(output, cwd, audio):
    results = []
    acoustic = _audio_values() if audio else None
    arms = HEARING_ARMS + (("audio_bounded",) if audio else ())
    for length in (12, 96, 192):
        for delay in (0, 32, 160):
            for variant in range(2):
                samples, questions, truth = _hearing_case(length, delay, variant)
                sentences = _transcript(samples)
                states = {"bounded": _bounded_state(samples), "zero": "", "summary": _text_summary(sentences),
                          "full": "\n".join(sentences)}
                if acoustic is not None:
                    states["audio_bounded"] = _bounded_state([(topic, acoustic.get(value) or UNKNOWN, cause)
                                                              for topic, value, cause in samples])
                for arm in arms:
                    state = states[arm]
                    answer = _answer({"task": "hearing", "arm": "bounded" if arm == "audio_bounded" else arm,
                                      "state": state, "questions": questions}, cwd)
                    observed = answer["answers"]
                    results.append({"length": length, "delay_events": delay, "variant": variant, "arm": arm,
                                    "answers": observed, "truth": truth, "questions": [q[0] for q in questions],
                                    "state_bytes": len(bytes.fromhex(state)) if arm.endswith("bounded") else len(state.encode()),
                                    "source_read_denied": answer["source_read_denied"],
                                    "correct": sum(a == b for a, b in zip(observed, truth, strict=True)),
                                    "answered": sum(a != UNKNOWN for a in observed)})
    _json(output / "hearing.json", {"cases": results, "acoustic_tokens": acoustic, "audio_tokens_total": 4 if audio else 0,
                                   "scope": "structured synthetic utterances and optional isolated speech tokens"})
    return results, acoustic


def _repo(index, nonlinear):
    slots = [f"p{index}{suffix}" for suffix in "abcd"]
    Random(100 + index).shuffle(slots)
    target, neighbor, shared, isolated = slots
    expression = "x + (x - 2) * (x - 4)" if nonlinear else "x"
    source = f"""def quote(x, mode, edit):
    first = int(edit == {target!r})
    second = int(edit == {neighbor!r})
    common = int(edit == {shared!r})
    other = int(edit == {isolated!r})
    if mode == 'target':
        return (x + {index}) * 3 + ({expression}) * first + x * common + 2 * x * other
    return (x - {index}) * 4 + x * second + x * common
"""
    namespace = {}
    exec(compile(source, f"<synthetic-repo-{index}>", "exec"), namespace)
    return namespace["quote"], source, slots, target


def _planning(output, cwd):
    results = []
    for repo in range(1, 7):
        nonlinear = repo >= 5
        program, source, slots, target = _repo(repo, nonlinear)
        menu = sorted(slots)
        training = {slot: [[program(x, mode, slot) - program(x, mode, "") for x in POSITIONS]
                           for mode in ("target", "neighbor")] for slot in slots}
        x = 9 + repo
        delta = program(x, "target", target) - program(x, "target", "")
        query = {"x": x, "delta": delta, "menu": menu}
        truth = {slot: [program(x, mode, slot) - program(x, mode, "") for mode in ("target", "neighbor")] for slot in slots}
        for arm, state in zip(PLANNING_ARMS, (training, {}, {}, source), strict=True):
            result = _answer({"task": "planning", "arm": arm, "state": state, "positions": POSITIONS, "query": query}, cwd)
            selection = result["answers"]["selection"]
            hidden = [(program(h, "target", selection) == program(h, "target", target)
                       and program(h, "neighbor", selection) == program(h, "neighbor", "")) for h in (17, 23, 31)]
            predicted = result["answers"]["prediction"]
            compared = [(actual, actual == predicted[slot][i]) for slot, pair in truth.items()
                        for i, actual in enumerate(pair) if slot in predicted]
            results.append({"repo": repo, "family": "nonlinear" if nonlinear else "linear", "arm": arm,
                            "source_digest": digest(source), "request": query, "truth": truth, "result": result,
                            "hidden_passes": sum(hidden), "hidden_tests": len(hidden),
                            "located": selection == target, "counterfactuals": len(compared),
                            "counterfactuals_exact": sum(match for _, match in compared)})
    _json(output / "planning.json", {"cases": results, "learning_inputs": POSITIONS, "score_inputs": (17, 23, 31),
                                    "scope": "synthetic repository families and behavioral signatures"})
    return results


def run_impression(output, *, audio=False):
    output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(prefix="answer-", dir=output) as directory:
        cwd = Path(directory)
        hearing, acoustic = _hearing(output, cwd, audio)
        planning = _planning(output, cwd)
    bounded = [row for row in hearing if row["arm"] == "bounded"]
    planning_bounded = [row for row in planning if row["arm"] == "bounded"]
    checks = {
        "answer_time_source_read_blocked": all(r["source_read_denied"] for r in hearing)
        and all(r["result"]["source_read_denied"] for r in planning),
        "specified_byte_budget": all(r["state_bytes"] == STATE_BYTES for r in bounded)
        and all(r["state_bytes"] <= STATE_BYTES for r in hearing if r["arm"] == "summary"),
        "short_bounded_hearing_answers_and_abstains": all(r["correct"] == 5 for r in bounded
                                                         if r["length"] + r["delay_events"] < 150),
        "bounded_hearing_records_failures_under_interference": any(r["correct"] < 5 for r in bounded
                                                                   if r["length"] + r["delay_events"] >= 192),
        "full_text_and_empty_controls": all(r["correct"] == 5 for r in hearing if r["arm"] == "full")
        and all(r["correct"] == 1 and r["answered"] == 0 for r in hearing if r["arm"] == "zero"),
        "bounded_planning_generalizes_within_covered_family": all(r["hidden_passes"] == 3 for r in planning_bounded
                                                                  if r["family"] == "linear"),
        "bounded_planning_exposes_out_of_family_failure": all(r["hidden_passes"] == 0 for r in planning_bounded
                                                              if r["family"] == "nonlinear"),
        "source_planning_control": all(r["hidden_passes"] == 3 for r in planning if r["arm"] == "source"),
    }
    if acoustic is not None:
        checks["closed_vocabulary_speech_tokens_recognized"] = all(expected == heard for expected, heard in acoustic.items())
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("task", "arm", "opportunities", "correct", "answered_or_located"))
        for arm in sorted({r["arm"] for r in hearing}):
            rows = [r for r in hearing if r["arm"] == arm]
            writer.writerow(("hearing", arm, sum(len(r["truth"]) for r in rows), sum(r["correct"] for r in rows),
                             sum(r["answered"] for r in rows)))
        for arm in PLANNING_ARMS:
            rows = [r for r in planning if r["arm"] == arm]
            writer.writerow(("planning", arm, sum(r["hidden_tests"] for r in rows), sum(r["hidden_passes"] for r in rows),
                             sum(r["located"] for r in rows)))
    report = {"passed": all(checks.values()), "checks": checks, "hearing_questions_per_arm": 90,
              "planning_repositories_per_arm": 6, "planning_hidden_tests_per_arm": 18,
              "synthetic_audio_enabled": audio,
              "speech_tokens_correct": sum(expected == heard for expected, heard in (acoustic or {}).items()),
              "speech_token_opportunities": len(acoustic or {}), "source": SOURCE, "scope": "step_4_local_impression_pilot"}
    _json(output / "summary.json", report)
    return report
