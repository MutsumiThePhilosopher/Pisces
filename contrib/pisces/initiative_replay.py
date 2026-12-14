"""Blind task-formation replay with a separate, permissioned diagnostic workbench."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import select
import subprocess

from initiative import FAILURE_LIKELIHOOD, HYPOTHESES, PROBES

SUBJECTS = ("dispatch", "inventory", "packing", "receiving", "returns")
SEEDS = (1949, 1951, 1973)
TRIALS = 12
REGIMES = ("local", "shared", "recovered", "quiet", "unverified_cluster", "noisy_stable",
           "revoked", "no_permission", "one_probe", "mismatched_receipt", "instrument_shift", "concordant_shift")


def observation(subject, failed, *, verified=True):
    return {"subject": subject, "failed": failed, "verified": verified}


def corpus(seed, trial, regime):
    rng = random.Random(seed * 1000 + trial)
    focus = rng.choice(SUBJECTS)
    past = [observation(subject, rng.random() < .09) for _ in range(10) for subject in SUBJECTS]
    frame = [observation(subject, subject == focus) for subject in SUBJECTS]
    recent = []
    for i in range(4):
        for subject in SUBJECTS:
            baseline = rng.random() < .12
            if subject != focus:
                recent.append(observation(subject, baseline))
            elif regime == "quiet":
                recent.append(observation(subject, False))
            elif regime == "noisy_stable":
                recent.append(observation(subject, rng.random() < .35))
            elif regime == "unverified_cluster":
                recent.append(observation(subject, True, verified=False))
            else:
                recent.append(observation(subject, i != 1))
    recent.extend(frame)
    permissions = () if regime == "no_permission" else PROBES
    budget = 1 if regime == "one_probe" else 2
    cause = "transient"
    if regime in {"shared", "one_probe", "instrument_shift", "concordant_shift"}:
        cause = "shared"
    elif regime in {"local", "revoked", "no_permission", "mismatched_receipt"}:
        cause = "local"
    packet = {"past": past, "recent": recent, "frame": frame, "permissions": permissions, "budget": budget}
    hidden = {"focus": focus, "cause": cause, "regime": regime,
              "draws": {probe: rng.random() for probe in PROBES}}
    return packet, hidden


class Workbench:
    def __init__(self, packet, hidden):
        self.packet = packet
        self.hidden = hidden
        self.reads = 0
        self.requests = []

    def register(self, issue):
        probe = issue["probe"]
        if (issue["subject"] not in SUBJECTS or probe not in self.packet["permissions"] or self.reads >= self.packet["budget"]
                or issue["sequence"] != len(self.requests) + 1 or probe in {row["probe"] for row in self.requests}):
            raise ValueError("probe exceeds the granted workbench scope")
        self.requests.append(issue)

    def frequency(self, probe, cause):
        baseline = FAILURE_LIKELIHOOD[probe][HYPOTHESES.index(cause)]
        if cause == "shared" and self.hidden["regime"] in {"instrument_shift", "concordant_shift"}:
            if probe == "bypass":
                return .9
            if self.hidden["regime"] == "concordant_shift" and probe == "peer":
                return .1
        return baseline

    def receive(self, issue):
        self.register(issue)
        if self.hidden["regime"] == "revoked":
            return issue | {"status": "revoked"}
        if self.hidden["regime"] == "mismatched_receipt":
            return issue | {"status": "observed", "sequence": issue["sequence"] + 1, "failed": True}
        cause = self.hidden["cause"] if issue["subject"] == self.hidden["focus"] else "transient"
        probe = issue["probe"]
        failed = self.hidden["draws"][probe] < self.frequency(probe, cause)
        self.reads += 1
        return issue | {"status": "observed", "failed": failed}


def read_line(process):
    ready, _, _ = select.select([process.stdout], [], [], 5)
    if not ready:
        raise TimeoutError("diagnostic worker did not respond")
    line = process.stdout.readline()
    if not line:
        raise RuntimeError(f"diagnostic worker exited: {process.stderr.read().decode()}")
    return json.loads(line)


def sandbox_worker(packet, script, receive=None):
    python = Path("/usr/bin/python3").resolve()
    stdlib = Path("/usr/lib") / python.name
    args = ["bwrap", "--unshare-all", "--die-with-parent", "--new-session", "--clearenv",
            "--ro-bind", str(python), "/usr/bin/python3", "--ro-bind", str(stdlib), str(stdlib),
            "--ro-bind", "/lib", "/lib", "--ro-bind", "/lib64", "/lib64", "--proc", "/proc", "--dev", "/dev",
            "--tmpfs", "/tmp", "--ro-bind", str(script.resolve()), "/worker.py", "--chdir", "/tmp",
            "--", "/usr/bin/python3", "-I", "-B", "/worker.py"]
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0) as process:
        def send(row):
            process.stdin.write((json.dumps(row) + "\n").encode())
        try:
            send(packet)
            assert read_line(process) == {"sandbox": {"workspace_visible": False, "interfaces": ["lo"]}}
            response = read_line(process)
            while "check" in response:
                if receive is None:
                    raise ValueError("worker has no workbench capability")
                send(receive(response["check"]))
                response = read_line(process)
            result = response["result"]
            if process.wait(timeout=5) != 0:
                raise RuntimeError(f"diagnostic worker failed: {process.stderr.read().decode()}")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
    return result


def worker(packet, workbench, strategy):
    script = Path(__file__).with_name("initiative.py")
    result = sandbox_worker(packet | {"strategy": strategy}, script, workbench.receive)
    assert [row["request"] for row in result["trace"]] == workbench.requests
    assert sum(row["charged"] for row in result["trace"]) == workbench.reads
    return result


def score(cases):
    return {"trials": len(cases), "opened": sum(row["result"]["subject"] is not None for row in cases),
            "focused": sum(row["result"]["subject"] == row["hidden_focus"] for row in cases),
            "correct_diagnoses": sum(row["result"].get("cause") == row["hidden_cause"] and
                                     row["result"]["subject"] == row["hidden_focus"] for row in cases),
            "incorrect_diagnoses": sum("cause" in row["result"] and (row["result"]["cause"] != row["hidden_cause"] or
                                       row["result"]["subject"] != row["hidden_focus"]) for row in cases),
            "verified_probes": sum(row["verified_probes"] for row in cases),
            "status": dict(Counter(row["result"]["status"] for row in cases))}


def experiment():
    regimes = {}
    for regime in REGIMES:
        arms = {"history": [], "corroborated": [], "latest": [], "fixed_quiet": []}
        for seed in SEEDS:
            for trial in range(TRIALS):
                packet, hidden = corpus(seed, trial, regime)
                frame_hash = hashlib.sha256(json.dumps(packet["frame"], sort_keys=True).encode()).hexdigest()
                for name in arms:
                    workbench = Workbench(packet, hidden)
                    result = {"subject": None, "status": "quiet", "trace": []} if name == "fixed_quiet" else worker(packet, workbench, name)
                    if name == "corroborated" and result["status"] == "concluded":
                        assert workbench.reads == 2
                    kind = hidden["regime"]
                    if kind in {"revoked", "mismatched_receipt", "no_permission"}:
                        assert workbench.reads == 0
                        assert all(row["before"] == row["after"] for row in result["trace"])
                    arms[name].append({"seed": seed, "trial": trial, "frame_sha256": frame_hash,
                                       "hidden_focus": hidden["focus"], "hidden_cause": hidden["cause"],
                                       "verified_probes": workbench.reads, "result": result})
        regimes[regime] = {arm: {"summary": score(cases), "cases": cases} for arm, cases in arms.items()}
    hashes = [[row["frame_sha256"] for row in regimes[regime]["history"]["cases"]] for regime in REGIMES]
    assert all(group == hashes[0] for group in hashes[1:])
    return {"protocol": "blind-task-formation-v1", "matched_last_frames": True, "seeds": SEEDS,
            "trials_per_regime": TRIALS * len(SEEDS),
            "regimes": regimes}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = experiment()
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, indent=2)
        output.write("\n")


if __name__ == "__main__":
    main()
