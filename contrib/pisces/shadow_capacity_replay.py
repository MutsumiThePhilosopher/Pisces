"""Measure shadow retention, capacity and new-subject transfer on paired receipt tapes."""

import argparse
from collections import defaultdict
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import random
from statistics import mean
import tempfile
import time

from ledger import Ledger
from prediction import CHECK_COST, FOUND, MISSED_FOUND_COST
from shadow_memory import ShadowMemory, probability, update_subject_score, verified_observation
from shadow_prequential import Replay, pick
from shadow_store_replay import candidate, controller, grant, push

WIDTHS = (8, 24)
SEEDS = (1871, 1873, 1877)
PHASES = ("isolated_reversal", "group_reversal", "group_recovery")
CALIBRATION = 6
ROUNDS = 6
MIN_GROUP_PEERS = 3
HIGH, LOW = .9, .1


class SubjectEvidence:
    """Bound each object's residual independently. A group prior reads other objects once each."""

    def __init__(self, groups):
        self.groups = groups
        self.observed = {}

    def update(self, ledger, candidate_id):
        subject, target = verified_observation(ledger, candidate_id, self.groups)
        self.observed[subject] = update_subject_score(self.observed.get(subject, 0.0), target)

    def predict(self, subject, *, transfer=False):
        if subject in self.observed:
            return probability(self.observed[subject])
        if transfer:
            peers = [score for name, score in self.observed.items() if self.groups[name] == self.groups[subject]]
            if len(peers) >= MIN_GROUP_PEERS:
                return probability(mean(peers))
        return .5


def tape(seed, width):
    rng = random.Random(seed)
    rising = [f"changed-{index:02d}" for index in range(width)]
    steady = [f"retained-{index:02d}" for index in range(width)]
    unseen = ("new-changing", "new-exception", "new-retained")
    groups = {name: "a" for name in (*rising, *unseen[:2])} | {name: "b" for name in (*steady, unseen[2])}
    roster = [*rising, *steady]
    rng.shuffle(roster)
    calibration = [(name, rng.random() < (HIGH if name in rising else LOW))
                   for name in roster for _ in range(CALIBRATION)]
    held_out = []
    for phase in PHASES:
        for lap in range(ROUNDS):
            order = [*rising, *steady]
            rng.shuffle(order)
            for name in order:
                if name in steady:
                    rate, role, intermittent = LOW, "retention", False
                else:
                    rate = LOW if phase == "group_reversal" or (phase == "isolated_reversal" and name == rising[0]) else HIGH
                    role = "changed" if name == rising[0] else "trained_peer"
                    intermittent = (lap + rising.index(name)) % 3 == 0
                held_out.append((phase, lap, name, role, rng.random() < rate, intermittent))
            current = LOW if phase == "group_reversal" else HIGH
            for name, role, rate in zip(unseen, ("new_peer", "new_exception", "new_steady"), (current, 1 - current, LOW), strict=True):
                held_out.append((phase, lap, name, role, rng.random() < rate, False))
    return groups, roster, calibration, held_out


def feedback(fixture, snap, target, version, subject, truth, verify, shared, independent):
    receipt = fixture.finish(subject, target, version, snap, "check" if verify else "rest", truth)
    if verify:
        if not shared.update(fixture.ledger, receipt["candidate"]):
            raise ValueError("repeated verified receipt in capacity replay")
        independent.update(fixture.ledger, receipt["candidate"])


def evaluate(groups, roster, calibration, held_out, schedule):
    ledger = Ledger(":memory:", replay=True, predictor="experience")
    with closing(ledger.db):
        fixture = Replay(ledger, groups)
        shared, independent = ShadowMemory(groups), SubjectEvidence(groups)
        for subject, truth in calibration:
            snap, target, version = fixture.begin(subject)
            feedback(fixture, snap, target, version, subject, truth, True, shared, independent)
        frozen = fixture.store.status()["p_found"].copy()
        baseline_independent = {name: independent.predict(name) for name in groups}
        order_summary = [{"subject": subject, "shadow": frozen[subject], "per_subject": baseline_independent[subject]}
                         for subject in roster]

        rows = []
        for phase, lap, subject, role, truth, selected in held_out:
            snap, target, version = fixture.begin(subject)
            before = fixture.store.status()
            forecasts = {"experience": snap["forecasts"]["check"]["p_found"], "frozen": frozen[subject],
                         "native_shadow": before["p_found"][subject], "shared_rank_one": shared.probability(subject),
                         "per_subject": independent.predict(subject), "per_subject_transfer": independent.predict(subject, transfer=True)}
            if role == "retention":
                assert forecasts["native_shadow"] == frozen[subject]
                assert forecasts["per_subject"] == forecasts["per_subject_transfer"] == baseline_independent[subject]
            verify = role in {"changed", "trained_peer"} and (schedule == "all_selected" or selected)
            rows.append({"phase": phase, "round": lap, "subject": subject, "role": role,
                         "before_receipt": forecasts, "verified": verify, "found": truth})
            feedback(fixture, snap, target, version, subject, truth, verify, shared, independent)
            after = fixture.store.status()
            assert after["last_error"] is None and after["updates"] == before["updates"] + int(verify)
        later_distance = {mode: mean(abs(row[mode] - .5) for row in order_summary[len(roster) // 2:])
                          for mode in ("shadow", "per_subject")}
        return {"calibration_order": order_summary, "later_calibration_mean_distance_from_half": later_distance,
                "rehearsed": len(calibration), "verified_after_calibration": sum(row["verified"] for row in rows),
                "score": summarize(rows), "rows": rows}


def summarize(rows):
    buckets = defaultdict(list)
    for row in rows:
        for key in ("overall", f"phase:{row['phase']}", f"role:{row['role']}", f"{row['phase']}:{row['role']}"):
            buckets[key].append(row)
    result = {}
    for group, samples in buckets.items():
        scores = {}
        for arm in samples[0]["before_receipt"]:
            actions = [pick(row["before_receipt"][arm]) for row in samples]
            scores[arm] = {"brier": mean((row["before_receipt"][arm] - row["found"]) ** 2 for row in samples),
                           "choices_check": actions.count("check"),
                           "missed_found": sum(action == "rest" and row["found"] for action, row in zip(actions, samples, strict=True)),
                           "mean_counterfactual_cost": mean(CHECK_COST if action == "check" else MISSED_FOUND_COST * row["found"]
                                                           for action, row in zip(actions, samples, strict=True))}
        result[group] = {"trials": len(samples), "verified": sum(row["verified"] for row in samples), "scores": scores}
    return result


def native_sample(directory, *, subject_budget=False):
    subjects = [f"native-{i:02d}" for i in range(12)]
    manifest = directory / "enrollment.json"
    manifest.write_text(json.dumps(dict.fromkeys(subjects, "local")) + "\n", encoding="utf-8")
    observed = []
    with controller(directory / "native", manifest, predictor="experience", subject_budget=subject_budget) as (process, ask):
        with (directory / "native-before-receipt.jsonl").open("w", encoding="utf-8") as output:
            for subject in subjects:
                grant(ask, 1, True, subject)
                push(ask, "health", f"healthy-{subject}", {"healthy": True}, subject=subject)
                for version in (1, 2):
                    target = f"{subject}-expectation-{version}"
                    push(ask, "expectation", target, {"due": int(time.time()) - 1, "label": "Shadow capacity sample"},
                         subject=subject, version=version)
                    identifier = candidate(process, ask, target)
                    status = ask("status")
                    before = {"subject": subject, "version": version, "updates": status["shadow"]["updates"],
                              "shadow": status["shadow"]["p_found"][subject],
                              "checkpoint": status["shadow"]["sha256"]}
                    assert before["updates"] == len(observed)
                    if subject_budget:
                        comparison = status["shadow"]["subject_budget"]
                        assert comparison["updates"] == before["updates"]
                        before["subject_budget"] = comparison["p_found"][subject]
                    output.write(json.dumps(before) + "\n")
                    output.flush()
                    os.fsync(output.fileno())
                    push(ask, "lookup", f"verified-{target}", {"expected_version": version, "found": True},
                         subject=subject, version=version)
                    settled = ask("settle", candidate=identifier)
                    assert settled["observed"] == FOUND
                    observed.append(before)
        final = ask("status")["shadow"]
        assert final["updates"] == len(observed)
    with controller(directory / "native", manifest, predictor="experience", subject_budget=subject_budget) as (_, ask):
        resumed = ask("status")["shadow"]
        for key in ("updates", "sha256", "p_found"):
            assert final[key] == resumed[key]
        if subject_budget:
            assert final["subject_budget"] == resumed["subject_budget"]
    return {"forecasts": observed, "final": final, "resume_matches": True}


def experiment(directory):
    result = {}
    for width in WIDTHS:
        for seed in SEEDS:
            inputs = tape(seed, width)
            result[f"{width}:{seed}"] = {"per_group_calibrated": width, "seed": seed,
                                         "tape_sha256": hashlib.sha256(json.dumps(inputs).encode()).hexdigest()}
            for schedule in ("all_selected", "intermittent"):
                result[f"{width}:{seed}"][schedule] = evaluate(*inputs, schedule)
    return {"protocol": "shadow-capacity-retention-transfer-v1", "calibration_per_subject": CALIBRATION,
            "rounds_per_phase": ROUNDS, "min_group_peers": MIN_GROUP_PEERS, "runs": result, "native": native_sample(directory)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", required=True, type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    args.evidence.mkdir(mode=0o700, parents=True)
    result = experiment(args.evidence)
    with (args.evidence / "replay.json").open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
