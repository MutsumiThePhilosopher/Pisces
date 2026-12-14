"""Use retrieved method signatures to admit local, pre-reviewed experiments only."""

from collections import Counter
import json
from pathlib import Path
import time

import numpy as np
from scipy import signal

from sound_replay import KNOWN, NOVEL, load, train, variant

ROOT = Path(__file__).parent
METHODS = {
    "resample": ("fourier method", "x , num"),
    "resample_poly": ("polyphase filtering", "up / down"),
}


def admitted(record):
    if not record["gap"] or record["gap"]["topic"] != "speed":
        return []
    allowed = []
    for page in record.get("search", {}).get("sources", []):
        for name, terms in METHODS.items():
            if page["url"] != f"https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.{name}.html":
                continue
            text = " ".join(page["excerpts"]).lower()
            if all(term in text for term in terms):
                allowed.append(name)
    return sorted(set(allowed))


def classify(memory, samples, method):
    # No access to the waveform's true rate or its label.
    initial = memory.hear(samples)
    if method == "baseline" or initial[0] is not None:
        return initial[0], 1, initial[1]
    best = initial
    trials = 1
    for scale in (96, 104, 92, 108):
        if method == "resample":
            candidate = signal.resample(samples, round(len(samples)*scale/100))
        elif method == "resample_poly":
            candidate = signal.resample_poly(samples, scale, 100)
        else:
            raise ValueError(method)
        prediction = memory.hear(candidate)
        trials += 1
        if prediction[1] > best[1]:
            best = prediction
    return best[0], trials, best[1]


def measure(method, memory, mapping, samples):
    totals = {}
    started = time.process_time()
    for group, items in samples.items():
        counts = Counter()
        for sample, answer in items:
            index, cost, _ = classify(memory, sample, method)
            predicted = mapping.get(index)
            counts["passes"] += cost
            if answer is None:
                counts["rejected" if predicted is None else "false_match"] += 1
            else:
                counts["correct" if predicted == answer else "unknown" if predicted is None else "wrong"] += 1
        totals[group] = dict(counts)
    return totals, round(time.process_time() - started, 4)


def dataset(sounds, seed, n):
    rng = np.random.default_rng(seed)
    data = {key: [] for key in ("ordinary", "speed", "noise", "novel")}
    for name in KNOWN + NOVEL:
        for _ in range(n):
            if name in NOVEL:
                data["novel"].append((variant(sounds[name], rng, 18), None))
                continue
            for key, speed, snr in (("ordinary", 1., 24), ("noise", 1., 6),
                                    ("speed", rng.choice([.93, .95, 1.05, 1.07]), 18)):
                data[key].append((variant(sounds[name], rng, snr, speed), name))
    return data


def decide(results):
    base = results["baseline"]
    def eligible(row):
        return (all(row[k].get("correct", 0) >= base[k].get("correct", 0)
                    for k in ("ordinary", "noise", "speed")) and
                row["novel"].get("false_match", 0) <= base["novel"].get("false_match", 0) and
                row["speed"].get("wrong", 0) <= base["speed"].get("wrong", 0))
    return max((k for k,v in results.items() if eligible(v)),
               key=lambda key: results[key]["speed"].get("correct", 0))


def run(record):
    sounds = {name: load(name) for name in KNOWN + NOVEL}
    memory, mapping, _ = train(sounds, 1421, .94)
    output = {"methods": admitted(record), "cpu_seconds": {}}
    for stage, seed, n in (("development", 7053, 5), ("holdout", 8401, 10)):
        data = dataset(sounds, seed, n)
        output[stage] = {}
        for method in ["baseline"] + output["methods"]:
            scores, seconds = measure(method, memory, mapping, data)
            output[stage][method] = scores
            output["cpu_seconds"][stage + "_" + method] = seconds
        if stage == "development":
            output["selected"] = decide(output[stage])
    selected = output["selected"]
    check = {k: v for k,v in output["holdout"].items() if k in {"baseline", selected}}
    output["validated"] = decide(check)
    return output


if __name__ == "__main__":
    record = json.loads((ROOT / "evidence/research-search.json").read_text())
    print(json.dumps(run(record), indent=2))
