"""Independent evaluator-side verifier for retained evidence and worker traces."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np


def load(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_trace(trace, state_bytes, history_start=None):
    sealed, result = trace["sealed"], trace["result"]
    policy = sealed["policy"]
    require(trace["protocol"] == ["boot", "sealed", "state", "state_ready", "query", "result"],
            "unexpected message sequence")
    require(trace["query_after_seal"] and sealed["sealed_wall_ns"] <= trace["checkpoint_sent_wall_ns"]
            <= sealed["restored_wall_ns"] <= trace["query_started_wall_ns"]
            <= trace["query_generated_wall_ns"] <= result["query_received_wall_ns"], "invalid chronology")
    if history_start is not None:
        require(sealed["sealed_wall_ns"] <= history_start <= trace["checkpoint_sent_wall_ns"],
                "history existed before seal")
    require(policy["policy"] == "linux-libseccomp-deny-default" and policy["tsync"], "missing syscall wall")
    require(policy["fds"] == [0, 1, 2] and not policy["open_files_after_seal"]
            and not policy["network_after_seal"], "unexpected capabilities")
    require(sealed["bootstrap_network_guard"]["tsync"], "bootstrap network filter missing")
    require(all(sealed["probes"][name] == {"errno": 1, "rc": -1}
                for name in ("native_open", "native_socket", "native_dup_stdin")), "kernel probes failed")
    require(all(sealed["probes"][name].get("blocked") for name in ("python_open", "python_socket")),
            "Python probes failed")
    require(all(event["phase"] == "sealed_probe" for event in result["network_events"]),
            "unexpected socket activity")
    require(all(event["phase"] in {"bootstrap", "load_core", "sealing", "sealed_probe"}
                for event in result["reads"]), "unexpected late file activity")
    require(sealed["state_bytes"] == result["state_bytes_after"] == state_bytes, "wrong state size")
    require(not trace["stderr"], "unexpected worker stderr")


def check_snapshot(path, model, expected_sha):
    checkpoint = load(path)
    payload = checkpoint["payload"]
    serialized = lambda value: json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()
    require(hashlib.sha256(serialized(payload)).hexdigest() == checkpoint["sha256"] == expected_sha,
            f"checkpoint hash mismatch: {path}")
    require(payload["model_sha256"] == sha(model), "invalid model identity")
    return hashlib.sha256(serialized(payload["numeric"])).hexdigest()


def verify_calibration(root, prereg, base):
    path = root / "ni1-calibration"
    config = load(prereg / "NI-1-calibration.json")
    lock = load(path / "dev-lock.json")
    require(lock["prereg_sha256"] == sha(prereg / "NI-1-calibration.json"), "calibration preregistration changed")
    for name, model_hash in lock["models"].items():
        require(sha(path / name) == model_hash, f"calibrated model changed: {name}")
    for family, models in lock["mean_brier"].items():
        for kind, losses in models.items():
            require(lock["model_selection"][family][kind] == lock["grid"][np.argmin(losses)],
                    "calibration selection diverged from DEV objective")
    expected = {(family, config["confirmation_world_seed_base"] + 1000 * i + j, seed)
                for i, family in enumerate(config["families"])
                for j in range(config["confirmation_worlds_per_family"])
                for seed in config["encoder_seeds"]}
    observed = {}
    summary = load(path / "summary.json")
    trace_count = 0
    with gzip.open(path / "worlds.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            family, world, seed = row["family"], row["world"], row["seed"]
            key = family, world, seed
            require(key not in observed, "duplicate calibration world/seed")
            arms = row["arms"]
            require(set(arms) == {"delta_a", "delta_b", "stat_a", "stat_b"}, "calibration arms mismatch")
            for name, arm in arms.items():
                kind, side = name.split("_")
                audit = arm["audit"]
                check_trace(audit, base["state_budget_bytes"], row["history_start_ns"])
                require(audit["model_sha256"] == lock["models"][f"{family}-{kind}-{seed}.npz"],
                        "wrong frozen calibration model")
                logits = np.reshape(audit["result"]["logits"], (2, 4, 4))
                weights = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
                p = weights / np.sum(weights, axis=-1, keepdims=True)
                oracle = np.asarray(row["gold"][side])
                error = 1 - 2 * (p * oracle).sum(axis=-1) + (p * p).sum(axis=-1)
                np.testing.assert_allclose(error.mean(axis=1), arm["brier"], rtol=1e-12, atol=1e-14)
                trace_count += 1
            observed[key] = (np.array(arms["stat_a"]["brier"]) + arms["stat_b"]["brier"]
                             - arms["delta_a"]["brier"] - arms["delta_b"]["brier"]) / 2
    require(set(observed) == expected, "missing or unexpected calibration worlds")
    for family in config["families"]:
        values = [observed[key] for key in sorted(expected) if key[0] == family]
        world_rows = np.reshape(values, (-1, len(config["encoder_seeds"]), 2)).mean(axis=1)
        boot = base["bootstrap"]
        idx = np.random.default_rng(boot["seed"]).integers(len(world_rows), size=(boot["draws"], len(world_rows)))
        np.testing.assert_allclose(world_rows.mean(axis=0), summary[family]["stat_minus_delta"], atol=1e-12)
        np.testing.assert_allclose(np.percentile(world_rows[idx].mean(axis=1), boot["interval"], axis=0).T,
                                   summary[family]["ci"], atol=1e-12)
    return trace_count


def verify(root):
    prereg = root.parent / "PREREG"
    ni1, ni2 = root / "ni1", root / "ni2"
    settings = load(prereg / "NI-1.json")
    summary = load(ni1 / "summary.json")
    require(summary["prereg_sha256"] == sha(prereg / "NI-1.json"), "NI-1 preregistration changed")
    expected = Counter((family, settings["world_seed_base"] + i * 1000 + j, seed)
                       for i, family in enumerate(settings["families"])
                       for j in range(settings["worlds_per_family"]) for seed in settings["encoder_seeds"])
    found = Counter()
    costs = []
    read_ns = []
    phase_roots = Counter()
    fields = {"a", "b", "a_from_b", "b_from_a", "zero", "frozen", "unrelated", "stat_a", "stat_b"}
    with gzip.open(ni1 / "worlds.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            family, world, seed = row["family"], row["world"], row["seed"]
            found[family, world, seed] += 1
            require(set(row["audits"]) == set(row["state_hashes"]) == set(row["logits"]) == fields,
                    "missing/unknown pilot arm")
            for arm, trace in row["audits"].items():
                check_trace(trace, settings["state_budget_bytes"], row["history_start_ns"])
                require(trace["sealed"]["checkpoint_sha256"] == row["state_hashes"][arm], "snapshot mismatch")
                model_kind = "stat" if arm.startswith("stat") else "delta"
                require(trace["model_sha256"] == sha(ni1 / f"{model_kind}-{seed}.npz"), "model hash mismatch")
                require(np.array_equal(np.asarray(trace["result"]["logits"]),
                                       np.asarray(row["logits"][arm]).ravel()), "score/trace mismatch")
                for event in trace["result"]["reads"]:
                    if event["phase"] != "load_core":
                        continue
                    path = event["path"]
                    if Path(path).name in {"model.npz", "core.py"} or "/fixed/" in path or (Path(path).name == "fixed" and event["event"] == "os.listdir"):
                        source = "fixed model/core"
                    elif "python3.12" in path or path.endswith("closed_worker.py") or path == "/proc/self/maps":
                        source = "runtime source or diagnostic"
                    elif "/harness" in path:
                        source = "harness path listing"
                    else:
                        raise ValueError(f"unknown model bootstrap path: {path}")
                    phase_roots[source] += 1
                costs.append(trace["peak_rss_kib"])
                read_ns.append(trace["result"]["readout_ns"])
            for target, donor in (("a_from_b", "b"), ("b_from_a", "a")):
                require(row["state_hashes"][target] == row["state_hashes"][donor], "state transfer mismatch")
                require(row["logits"][target] == row["logits"][donor], "same-query transfer changed prediction")
            require(row["logits"]["zero"] == row["logits"]["frozen"], "freeze differs from unwritten state")
            if len(found) == 1:
                for arm in ("a", "b"):
                    after = check_snapshot(ni1 / f"checkpoint-{arm}.json", ni1 / f"delta-{seed}.npz",
                                           row["state_hashes"][arm])
                    require(after == row["audits"][arm]["result"]["state_sha_after"], "readout changed snapshot")
    require(found == expected, "missing or duplicate world/seed combinations")

    nav = load(ni2 / "summary.json")
    require(nav["prereg_sha256"] == sha(prereg / "NI-2.json"), "NI-2 preregistration changed")
    require(nav["cases_sha256"] == sha(prereg / "NI-2-cases.tsv"), "NI-2 cohort changed")
    nav_traces = load(ni2 / "audit.json")
    for trace in nav_traces.values():
        check_trace(trace, settings["state_budget_bytes"])
        require(trace["model_sha256"] == sha(ni2 / "navigation.npz"), "navigation model hash mismatch")
    trace = nav_traces["sketch"]
    after = check_snapshot(ni2 / "checkpoint.json", ni2 / "navigation.npz", trace["sealed"]["checkpoint_sha256"])
    require(after == trace["result"]["state_sha_after"], "navigation readout changed snapshot")
    cases = load(ni2 / "cases.json")
    sensitivity = {}
    for arm, score in nav["scores"].items():
        ranks = []
        for row in cases:
            order = [item["candidate"] for item in row["ranking"][arm]]
            require(set(order) == set(nav["candidate_order"]) and len(order) == len(set(order)),
                    "invalid candidate order")
            ranks.append(order.index(row["module"]) + 1)
            require(row["ranks"][arm] == ranks[-1], "invalid recorded rank")
        require(np.isclose(mean(1 / rank for rank in ranks), score["mrr"])
                and sum(rank == 1 for rank in ranks) == score["top1"]
                and sum(rank <= 3 for rank in ranks) == score["top3"] and len(ranks) == score["n"],
                "navigation summary mismatch")
        sensitivity[arm] = mean(1 / rank for rank, row in zip(ranks, cases) if row["case"] != "q18")

    return dict(worlds=len({(family, world) for family, world, _ in found}), world_seed_combinations=len(found),
                ni1_worker_traces=len(read_ns), ni2_worker_traces=len(nav_traces), load_core_audit_events=phase_roots,
                ni1_calibration_worker_traces=verify_calibration(root, prereg, settings),
                ni1_readout_ns=dict(zip(("p50", "p95", "p99"), np.percentile(read_ns, [50, 95, 99]).tolist())),
                ni1_worker_max_rss_kib=max(costs), ni2_excluding_misworded_q18_mrr=sensitivity,
                platform_bootstrap_scope="trusted adapter; Python audit before native file deny-default")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path(__file__).resolve().parent / "results")
    args = parser.parse_args()
    print(json.dumps(verify(args.results.resolve()), indent=2))
