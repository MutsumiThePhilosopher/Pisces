"""Open the independent scoring files after the sequential predictions are complete."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

from reading_policy import Budget, benefit, outcome
from reading_replay import VALIDATION, TRANSFER, TRAIN


def load(root, name, digest):
    raw = (root/(name+".json")).read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("measurements changed")
    labels = json.loads((root/(name+".score")).read_bytes())
    if labels["measured"] != digest:
        raise ValueError("referee mismatch")
    return json.loads(raw), labels


def evaluate(sessions, predictions, unlimited=False):
    digest = sha256()
    result, details = Counter(), {}
    probabilities, deviations, priors = [], [], []
    proxy = 0.
    for name, (session, labels) in sessions.items():
        rows = session["rows"]
        replay = predictions[name]["predictions"]
        stamp = Budget()
        record = Counter(total=labels["total"], opportunities=len(rows), calls=0, normal=0, large=0,
                         cpu_us=0, policy_us=predictions[name]["policy_us"], feature_us=session["feature_us"])
        seen = set()
        actions = []
        for row, (a, forecast), answers in zip(rows, replay, labels["hits"], strict=True):
            if not unlimited:
                stamp.advance(row["dt"])
                stamp.spend(a)
            actions.append(a)
            digest.update(json.dumps([a, forecast], separators=(",", ":")).encode()+b"\n")
            measurements = np.stack([outcome(value) for value in row["outcomes"]])
            if forecast is not None:
                deviations.extend(np.square(np.asarray(forecast["value"])-benefit(measurements)))
                if "means" in forecast:
                    probabilities.extend(np.square(np.asarray(forecast["means"])-measurements))
                if "weights" in forecast:
                    priors.extend(forecast["weights"])
            if a:
                record["calls"] += 1
                record["normal" if a == 1 else "large"] += 1
                record["cpu_us"] += row["outcomes"][a-1]["cpu_us"]
                proxy += float(benefit(measurements[a-1]))
                match = answers[a-1]
                if match is not None:
                    seen.add(match)
        record["exact"] = len(seen)
        record["starts"] = sum(labels["kinds"][i] == "start" for i in seen)
        record["updates"] = record["exact"]-record["starts"]
        result.update(record)
        details[name] = dict(**record, missed=sorted(set(range(labels["total"]))-seen),
                             action_hash=sha256(bytes(actions)).hexdigest())
    out = dict(**result, reward=round(proxy, 4), predictions=digest.hexdigest())
    if deviations:
        out["value_mse"] = round(float(np.mean(deviations)), 6)
    if probabilities:
        means = np.mean(probabilities, axis=0)
        for k, v in zip(("quality_mse", "log_cpu_mse", "readable_brier", "slow_brier"), means, strict=True):
            out[k] = round(float(v), 6)
    if priors:
        weights = np.asarray(priors)
        avg = weights.mean(0)
        kld = weights*np.log(np.maximum(weights, 1e-12)/np.maximum(avg, 1e-12))
        out["prior_spread_nats"] = round(float(kld.sum(1).mean()), 6)
    return dict(total=out, traces=details)


def report(root, file):
    run = json.loads(file.read_bytes())
    tests = VALIDATION if run["development"] else TRANSFER
    if tuple(run["tests"]) != tests or set(run["source"]) != set(TRAIN+tests):
        raise ValueError("unexpected cohort")
    sessions = {name: load(root, name, run["source"][name]) for name in tests}
    all_results, timings = {}, {}
    cases = []
    for scale in (1, 2):
        results = {name: dict(predictions=[[scale, None]]*len(session["rows"]), policy_us=0)
                   for name, (session, _) in sessions.items()}
        cases.append(dict(seed=0, name=f"unlimited-{scale}", details={}, results=results))
    for trial in cases+run["trials"]:
        name, seed = trial["name"], trial["seed"]
        metrics = evaluate(sessions, trial["results"], unlimited=seed == 0)
        info = dict(trial["details"])
        timing = dict(train_us=info.pop("train_us", None), policy_us=metrics["total"].pop("policy_us"))
        timing["by_trace"] = {k: v.pop("policy_us") for k, v in metrics["traces"].items()}
        key = name+"."+str(seed)
        if key in all_results:
            raise ValueError("duplicate arm")
        all_results[key] = dict(training=info, **metrics)
        timings[key] = timing
    observation = dict(run)
    del observation["trials"]
    return dict(**observation, trials=all_results), timings


if __name__ == "__main__":
    metrics, times = report(Path(sys.argv[1]), Path(sys.argv[2]))
    output = Path(sys.argv[3])
    for name, data in (("report", metrics), ("timing", times)):
        with output.with_suffix("."+name+".json").open("x") as stream:
            json.dump(data, stream, indent=2)
            stream.write("\n")
    for k, v in metrics["trials"].items():
        t = v["total"]
        print(k, t["exact"], "of", t["total"], t["calls"], "reads", t["large"], "enlarged",
              "OCR", round(t["cpu_us"]/1000, 1), "policy", round(times[k]["policy_us"]/1000, 1),
              "ms", t["reward"])
