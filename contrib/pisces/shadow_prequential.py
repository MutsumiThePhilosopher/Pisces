"""Score committed shadow forecasts before evidence, with selective feedback controls."""

import argparse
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
from prediction import CHECK_COST, FOUND, MIN_FEEDBACK, MISSED_FOUND_COST
from prediction_replay import NOW, event
from shadow_store import ShadowStore
from shadow_store_replay import SUBJECT, candidate, controller, grant, push

GROUPS = {"flipping": "local", "steady-high": "local", "steady-low": "local", "new-source": "local"}
RATES = {"flipping": (.9, .1, .9), "steady-high": (.9, .9, .9), "steady-low": (.1, .1, .1), "new-source": (.7, .7, .7)}
PHASES = ("stable", "reversal", "recovery")
SEEDS = (1511, 1523, 1531)
CALIBRATION = 10
OPPORTUNITIES = 24
REFRESH_PERIOD = 8


def pick(probability):
    return "check" if MISSED_FOUND_COST * probability >= CHECK_COST else "rest"


def corpus(seed):
    rng = random.Random(seed)
    training = [(subject, rng.random() < RATES[subject][0]) for _ in range(CALIBRATION)
                for subject in GROUPS if subject != "new-source"]
    holdout = [(phase, index, subject, rng.random() < rates[phase_index]) for phase_index, phase in enumerate(PHASES)
               for index in range(OPPORTUNITIES) for subject, rates in RATES.items()]
    return training, holdout


class Replay:
    def __init__(self, ledger, groups=GROUPS):
        self.ledger = ledger
        self.store = ShadowStore(ledger, groups)
        self.store.advance()
        self.versions = dict.fromkeys(groups, 0)
        self.now = NOW

    def ingest(self, kind, identifier, value, subject, version):
        result = self.ledger.ingest(event(kind, identifier, value, subject=subject, version=version, at=self.now))
        assert result["status"] == "applied"

    def begin(self, subject):
        self.now += 1
        self.versions[subject] += 1
        version = self.versions[subject]
        target = f"{subject}-{version}"
        if version == 1:
            self.ingest("health", f"online-{subject}", {"healthy": True}, subject, 1)
        self.ingest("grant", f"allow-{target}", {"action": "check", "allowed": True}, subject, version * 2 - 1)
        self.ingest("expectation", target, {"due": self.now - 1, "label": "Prospective verification"}, subject, version)
        snap = self.ledger.snapshot("timer", self.now)
        assert snap["target"]["id"] == target and "check" in snap["options"]
        return snap, target, version

    def finish(self, subject, target, version, snapshot, action, truth):
        result = self.ledger.propose(snapshot, {"action": action, "model": "script", "reason": "Prospective shadow trial."}, self.now)
        if action == "check":
            self.ingest("lookup", f"witness-{target}", {"expected_version": version, "found": truth}, subject, version)
        receipt = self.ledger.settle(result["id"], self.now)
        assert receipt["status"] == "applied"
        if action == "check":
            assert (receipt["observed"] == FOUND) == truth
            self.store.advance()
            assert self.store.status()["last_error"] is None
        self.ingest("grant", f"close-{target}", {"action": "check", "allowed": False}, subject, version * 2)
        return receipt


def evaluate(training, holdout, strategy):
    ledger = Ledger(":memory:", replay=True, predictor="experience")
    with closing(ledger.db):
        fixture = Replay(ledger)
        for subject, truth in training:
            snap, target, version = fixture.begin(subject)
            fixture.finish(subject, target, version, snap, "check", truth)
        frozen = fixture.store.status()["p_found"].copy()
        rows = []
        for phase, index, subject, truth in holdout:
            snap, target, version = fixture.begin(subject)
            shadow = fixture.store.status()["p_found"][subject]
            official = snap["forecasts"]["check"]
            probabilities = {"experience": official["p_found"], "shadow": shadow, "frozen": frozen[subject]}
            if strategy == "all_verified":
                action = "check"
            elif strategy.startswith("experience_"):
                action = pick(official["p_found"]) if len(official["feedback"]) >= MIN_FEEDBACK else "check"
            else:
                action = pick(shadow)
            forced = strategy.endswith("_refresh") and index % REFRESH_PERIOD == 0 and action == "rest"
            if forced:
                action = "check"
            count_before = fixture.store.status()["updates"]
            fixture.finish(subject, target, version, snap, action, truth)
            assert fixture.store.status()["updates"] == count_before + int(action == "check")
            rows.append({"phase": phase, "index": index, "subject": subject, "p_before": probabilities, "truth": truth,
                         "action": action, "forced_check": forced, "verified_feedback": action == "check"})
    return rows


def costs(rows, choose):
    actions = [choose(row) for row in rows]
    return {"checks": actions.count("check"), "missed_found": sum(action == "rest" and row["truth"] for row, action in zip(rows, actions)),
            "mean_cost": mean(CHECK_COST if action == "check" else MISSED_FOUND_COST * row["truth"]
                              for row, action in zip(rows, actions))}


def score(rows, strategy):
    by_phase = {}
    for phase in PHASES:
        by_phase[phase] = {}
        for subject in GROUPS:
            samples = [row for row in rows if row["phase"] == phase and row["subject"] == subject]
            result = {"actual": costs(samples, lambda row: row["action"]),
                      "forced_checks": sum(row["forced_check"] for row in samples)}
            if strategy == "all_verified":
                result["counterfactual"] = {key: {**costs(samples, lambda row: pick(row["p_before"][key])),
                                                  "brier": mean((row["p_before"][key] - row["truth"]) ** 2 for row in samples)}
                                          for key in ("experience", "shadow", "frozen")}
            by_phase[phase][subject] = result
    return by_phase


def native_sample(directory):
    manifest = directory / "native-enrollment.json"
    manifest.write_text(json.dumps({SUBJECT: "local"}) + "\n", encoding="utf-8")
    rows = []
    with controller(directory / "native", manifest, predictor="experience") as (process, ask):
        grant(ask, 1, True)
        push(ask, "health", "native-health", {"healthy": True})
        with (directory / "native-before-receipt.jsonl").open("w", encoding="utf-8") as output:
            for version, truth in enumerate((True,) * 4 + (False,) * 4 + (True,) * 4, 1):
                target = f"native-{version}"
                push(ask, "expectation", target, {"due": int(time.time()) - 1, "label": "Prospective native check"}, version=version)
                identifier = candidate(process, ask, target)
                view = ask("status")
                prediction = next(row["prediction"] for row in view["candidates"] if row["id"] == identifier)
                before = {"version": version, "candidate": identifier, "experience": prediction["p_found"],
                          "shadow": view["shadow"]["p_found"][SUBJECT], "checkpoint": view["shadow"]["sha256"],
                          "updates_before": view["shadow"]["updates"]}
                assert before["updates_before"] == version - 1
                output.write(json.dumps(before) + "\n")
                output.flush()
                os.fsync(output.fileno())
                push(ask, "lookup", f"native-witness-{version}", {"expected_version": version, "found": truth}, version=version)
                observed = ask("settle", candidate=identifier)["observed"]
                assert (observed == FOUND) == truth and ask("status")["shadow"]["updates"] == version
                rows.append({**before, "truth": truth, "observed": observed})
    return rows


def experiment(directory):
    results = {}
    for seed in SEEDS:
        training, holdout = corpus(seed)
        fingerprints = {key: hashlib.sha256(json.dumps(rows).encode()).hexdigest()
                        for key, rows in (("calibration", training), ("holdout", holdout))}
        results[str(seed)] = {"tape_sha256": fingerprints}
        for strategy in ("all_verified", "shadow_only", "shadow_refresh", "experience_only", "experience_refresh"):
            rows = evaluate(training, holdout, strategy)
            results[str(seed)][strategy] = {"score": score(rows, strategy), "rows": rows}
    return {"protocol": "shadow-predictions-before-receipts-v2", "calibration_per_seen_subject": CALIBRATION,
            "phase_opportunities_per_subject": OPPORTUNITIES, "refresh_period": REFRESH_PERIOD,
            "native": native_sample(directory), "seeds": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix="pisces-shadow-forecast-") as scratch:
        directory = args.evidence.resolve() if args.evidence else Path(scratch)
        if args.evidence:
            directory.mkdir(mode=0o700, parents=True)
        report = json.dumps(experiment(directory), indent=2) + "\n"
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report, end="")


if __name__ == "__main__":
    main()
