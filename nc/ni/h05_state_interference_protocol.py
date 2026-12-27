"""Frozen task panels, bounded comparison states and native I/O measurement."""
from collections import Counter
import json
from pathlib import Path
import resource
import subprocess
import tempfile
import time

import numpy as np

import h05_target_feedback as previous
from h05_target_feedback import app, cli, launch, native, parent, prior
from h05_open_learning_core import FEATURES
from ps06_particle_belief import digest

ROOT = Path(__file__).resolve().parent
REG = ROOT / "PREREG/H05-Open-Learning-State-Interference-v1.json"
LAST = ROOT / "results/h05-open-learning-target-feedback-v1"
FACTORIAL = {
    "inherit-both": ("fast", "trace"),
    "inherit-fast": ("fast",),
    "inherit-trace": ("trace",),
    "inherit-neither": (),
}
LIVE = (*FACTORIAL, "opposite-history")
NUMERIC = (*LIVE, "frozen", "zero-frozen")
SIMPLE = ("lexical", "literal", "recent-alias", "recent-description", "linear")
ARMS = (*NUMERIC, *SIMPLE)
TARGET_PANELS = ("native-labels", "stable-aliases", "new-aliases")
SOURCE_PANELS = ("familiar-cue", "new-cue", "old-holdout", "last-contract")


def config():
    cfg = previous.config()
    cfg["checkpoints"] = json.loads(REG.read_text())["checkpoints"]
    return cfg


def signature():
    manifest = json.loads((LAST / "stable-signature.json").read_text())
    inherited = {n: digest(LAST / n) for n in ("freeze.json", "verified.json")}
    if any(manifest[n] != h for n, h in inherited.items()):
        raise ValueError("inherited target evidence changed")
    paths = (REG, Path(__file__), ROOT / "h05_state_interference.py",
             ROOT / "verify_h05_state_interference.py", ROOT / "verify_h05_target_feedback.py")
    return dict(prior=previous.signature(), target_evidence=inherited,
                source={p.relative_to(ROOT.parents[1]).as_posix(): digest(p) for p in paths})


def packet_for(item, options):
    return cli.positions(item, {item["app"]: {"options": options}})[1]


def alternatives(options, seed, world, backend, panel):
    if panel == "native-labels":
        return options
    prefix = "sw" if panel == "stable-aliases" else "nv"
    identities = [
        f"{prefix}{i:x}{cli.token_hash(f'{seed}/{world}/{backend}/{panel}/{i}'):016x}"
        for i in range(len(options))
    ]
    return [[alias, record[1]] for alias, record in zip(identities, options, strict=True)]


def probes(cfg, seed, w, backend, surface, work, turn):
    q = native.fixture(seed, w, backend, work, turn, True)
    mode = previous.convention(cfg, w, surface, work)
    for panel in TARGET_PANELS:
        yield panel, q, mode
    for i, panel in enumerate(SOURCE_PANELS):
        change = panel == "last-contract"
        item = parent.item(seed, w, surface, "change" if change else "anchor", 1220 + 16 * turn + i, True)
        if panel == "familiar-cue":
            item["prompt"] = "Perform the usual edge-space cleanup."
        if panel == "new-cue":
            item["prompt"] = "Use the previously accepted rule for removing outer spaces."
        family = "changed-contract" if change else "retained-edge"
        yield panel, item, launch.convention(cfg, w, surface, family)


def deployed_cpu():
    sample = resource.getrusage(resource.RUSAGE_CHILDREN)
    return round((sample.ru_utime + sample.ru_stime) * 1e9)


def native_batch(item, options, indices, resources, whole=False):
    """The host alone maps positions to allowlisted fixed executable operations."""
    text = item["text"]
    if len(text.encode()) > 128 or "\0" in text:
        raise ValueError("invalid bounded text fixture")
    names = [options[i][0] for i in indices]
    if len(names) != len(set(names)) or not names:
        raise ValueError("bad operation list")
    old = native.old
    programs = {
        "perl": (old.PERL, "-e", old.PERL_CODE if whole else native.PERL),
        "jq": (old.JQ, "-Mc", old.JQ_CODE if whole else native.JQ),
    }
    args = [str(x) for x in programs[item["app"]]]
    payload = text if whole else {"text": text, "operations": names}
    wire = json.dumps(payload, ensure_ascii=False).encode()
    if whole and set(names) != {x[0] for x in options}:
        raise ValueError("independent batch must account for the full catalogue")
    before, cpu, host = time.monotonic_ns(), deployed_cpu(), time.process_time_ns()
    with tempfile.TemporaryDirectory(prefix="h05-interference-") as directory:
        child = subprocess.run(args, env=old.ENV, cwd=directory, input=wire, capture_output=True,
                               timeout=3, check=True)
    resources.update(processes=1, operations=len(names), stdin_bytes=len(wire), stdout_bytes=len(child.stdout),
                     stderr_bytes=len(child.stderr), argv_bytes=sum(len(x.encode()) + 1 for x in args),
                     wall_ns=time.monotonic_ns() - before, child_cpu_ns=deployed_cpu() - cpu,
                     host_cpu_ns=time.process_time_ns() - host)
    if child.stderr or len(child.stdout) > 8192:
        raise ValueError("invalid bounded result")
    raw = json.loads(child.stdout)
    if whole:
        if set(raw) != set(names):
            raise ValueError("full catalogue response differs")
        values = [raw[name] for name in names]
    else:
        if [entry["name"] for entry in raw] != names:
            raise ValueError("selected native order changed")
        values = [entry["result"] for entry in raw]
    return [dict(index=i, name=n, result=v) for i, n, v in zip(indices, names, values, strict=True)]


class Baseline:
    """Single-policy mutable state, with no unused experience kept on its behalf."""

    def __init__(self, mode):
        self.mode = mode
        if mode == "literal":
            self.state = np.zeros((4, 256), np.uint8)
        elif mode.startswith("recent"):
            self.state = np.zeros((128, 2), np.float32)
        elif mode == "linear":
            self.state = np.zeros((2, FEATURES), np.float32)
        else:
            self.state = np.zeros(0, np.float32)

    def key(self, option):
        return cli.token_hash(option[int(self.mode == "recent-description")]) % 128

    def feedback(self, item, options, packet, evidence):
        for row in evidence:
            i, hit = row["index"], row["success"]
            option = options[i]
            if self.mode == "literal":
                self.state[1:] = self.state[:-1].copy()
                self.state[0] = cli.literal_record(item["prompt"], *option, hit)
            elif self.mode.startswith("recent"):
                self.state *= .92
                self.state[self.key(option)] += (1, hit)
            elif self.mode == "linear":
                x = packet[i, :FEATURES]
                weight, trace = self.state
                logit = np.clip(x @ weight + packet[i, -2], -12, 12)
                trace[:] = .97 * trace + x ** 2
                weight[:] = (.996 * weight + .43 * (hit - 1 / (1 + np.exp(-logit))) * x /
                             np.sqrt(.08 + trace)).clip(-2, 2)

    def score(self, item, options, packet):
        base = packet[:len(options), -2].astype(float)
        if self.mode == "literal":
            # Reuse the inherited literal readout without allocating its unused states.
            return cli.Controls.score(self, "literal", item, options, packet).tolist()
        if self.mode.startswith("recent"):
            total, correct = self.state[[self.key(x) for x in options]].T
            base += (2 * correct - total) / (1 + total)
        if self.mode == "linear":
            base += packet[:len(options), :FEATURES] @ self.state[0]
        return base.tolist()

    @property
    def literal(self):
        return self.state
