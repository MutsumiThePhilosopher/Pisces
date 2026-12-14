"""Convert negative experimental evidence into a narrower question and test it."""

import json

from research_trial import ROOT, KNOWN, NOVEL, admitted, classify, dataset, load, train


def calibrate(rows):
    best = None
    for threshold in sorted({r[0] for r in rows}, reverse=True):
        accepted = [correct for score, correct in rows if score >= threshold]
        if len(accepted) >= 4 and all(accepted):
            best = threshold
    return best


def collect(memory, mapping, data, method):
    candidates = []
    for group, samples in data.items():
        for samples_in, truth in samples:
            if memory.hear(samples_in)[0] is not None:
                continue
            index, _, score = classify(memory, samples_in, method)
            if index is not None:
                candidates.append((group, score, mapping[index] == truth))
    return candidates


def followup(first, record):
    if first["validated"] != "baseline":
        return {"status": "not_triggered"}
    trial = first["development"]
    baseline = trial["baseline"]["speed"]
    candidates = [m for m in admitted(record) if m in trial and
                  trial[m]["speed"]["correct"] > baseline["correct"] and
                  trial[m]["speed"].get("wrong", 0) > baseline.get("wrong", 0)]
    if not candidates:
        return {"status": "no_accuracy_error_tradeoff"}
    method = min(candidates, key=lambda m: first["cpu_seconds"]["development_" + m])
    sounds = {name: load(name) for name in KNOWN + NOVEL}
    memory, mapping, _ = train(sounds, 1421, .94)
    development = collect(memory, mapping, dataset(sounds, 19223, 20), method)
    gate = calibrate([(score, correct) for _, score, correct in development])
    report = {"question": "Can a minimum similarity preserve new hits without adding false matches?",
              "method": method, "threshold": gate, "development_candidates": len(development)}
    if gate is None:
        return report | {"status": "insufficient_evidence"}
    checks = {}
    for seed in (29921, 29923, 29927):
        held = collect(memory, mapping, dataset(sounds, seed, 10), method)
        groups = {}
        for group in ("speed", "noise", "ordinary", "novel"):
            accepted = [ok for k, score, ok in held if k == group and score >= gate]
            groups[group] = {"additional_hits": sum(accepted), "additional_errors": len(accepted)-sum(accepted)}
        checks[seed] = groups
    valid = all(g["speed"]["additional_hits"] and not any(row["additional_errors"] for row in g.values())
                for g in checks.values())
    return report | {"checks": checks, "status": "candidate_only" if valid else "keep_baseline"}


if __name__ == "__main__":
    folder = ROOT / "evidence"
    print(json.dumps(followup(json.loads((folder / "research-trial.json").read_text()),
                              json.loads((folder / "research-search.json").read_text())), indent=2))
