"""Prospective fixtures, observation binding, and stateful experiment schedule."""
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from h05_open_learning_core import FEATURES, SLOTS
import h05_state_interference_protocol as earlier
from h05_state_interference_protocol import Baseline, cli, prior
import h05_stateful_native as env
from ps06_particle_belief import digest

ROOT = Path(__file__).resolve().parent
REG = ROOT / "PREREG/H05-Open-Learning-Stateful-Native-v1.json"
LAST = ROOT / "results/h05-open-learning-state-interference-v1"
ARMS = ("warm", "cold", "opposite", "frozen", "literal", "recent-description", "recent-token",
        "linear", "lexical", "fixed")
NEURAL = ("warm", "cold", "opposite", "frozen")
SIMPLE = ("literal", "recent-description", "recent-token", "linear", "lexical")
SOURCE_SINKS = ("warm", "literal", "recent-description", "recent-token", "linear")
LIVE = ("warm", "cold", "opposite", "literal", "recent-description", "recent-token", "linear")
SCORE_PANELS = ("cold", "matched", "autonomous", "revision", "retention")
RNG_BOOTSTRAP = 734922


def config():
    return json.loads(REG.read_text())


def signature():
    stable = json.loads((LAST / "stable-signature.json").read_text())
    inherited = {n:digest(LAST / n) for n in ("freeze.json", "verified.json")}
    if any(stable[n] != h for n,h in inherited.items()):
        raise ValueError("prior interference evidence drifted")
    code = tuple(ROOT / n for n in ("h05_stateful_native.py", "h05_stateful_protocol.py",
                                   "h05_stateful_run.py", "verify_h05_stateful.py"))
    return dict(inherited=inherited, prior=earlier.signature(), identities=env.identity(),
                candidates={a:[list(x) for x in v] for a,v in env.CATALOGUES.items()},
                files={f.relative_to(ROOT.parents[1]).as_posix():digest(f) for f in (*code, REG)})


@dataclass(frozen=True)
class Event:
    surface: str
    phase: str
    episode: int
    arm: str
    source: str
    sinks: tuple[str, ...]
    fixture: env.Fixture


def plan(seed, root, cfg):
    contract = root % 2
    for c in (0, 1):
        for i in range(cfg["source_episodes_per_contract"]):
            f = env.generate(seed, "zip", root, i, c, 0)
            yield Event("zip", "source", i, "fixed", f"archive-{c}", SOURCE_SINKS, f)
    for surface in env.SURFACES:
        if root not in range(cfg["roots"]):
            raise ValueError("out-of-panel root")
        for arm in ARMS:
            f = env.generate(seed, surface, root, 20, contract, 1)
            yield Event(surface, "cold", 0, arm, "initial", (), f)
        for i in range(cfg["target_practice_episodes"]):
            f = env.generate(seed, surface, root, 40 + i, contract, 0)
            yield Event(surface, "matched-practice", i, "fixed", "matched", LIVE, f)
        for arm in ARMS:
            f = env.generate(seed, surface, root, 60, contract, 1)
            yield Event(surface, "matched", 0, arm, "matched", (), f)
        for phase, tag, c in (("autonomous", 80, contract), ("revision", 120, 1-contract)):
            for i in range(cfg["target_practice_episodes"]):
                f = env.generate(seed, surface, root, tag + i, c, 0)
                for arm in ARMS:
                    yield Event(surface, f"{phase}-practice", i, arm, "online", (arm,) if arm in LIVE else (), f)
            for arm in ARMS:
                f = env.generate(seed, surface, root, tag + 20, c, 2)
                yield Event(surface, phase, 0, arm, "online", (), f)
        for arm in ARMS:
            f = env.generate(seed, surface, root, 160, contract, 2)
            yield Event(surface, "retention", 0, arm, "online", (), f)


def option_order(seed, root, event):
    # Public action presentation is a stable property of this world and episode.
    material = cli.token_hash(f"{seed}/{root}/{event.fixture.token}/display")
    return np.random.default_rng(material).permutation(6).tolist()


def fixed_order(seed, root, event):
    # An outcome-independent schedule uses position choices, not the hidden action labels.
    material = cli.token_hash(f"{seed}/{root}/{event.fixture.token}/fixed")
    return np.random.default_rng(material).permutation(6).tolist()


def numeric_context(event, positions, previous, turn):
    prompt = event.fixture.prompt
    if previous:
        result = previous["result"]
        last_action = env.CATALOGUES[event.surface][result["action"]][1]
        if result["observation"]:
            detail = result["observation"]
        elif result["status"]:
            detail = "The previous operation returned an error."
        else:
            detail = "The previous operation returned no output."
        prompt += f" Most recent operation: {last_action} Result: {detail}"
    item = {"app":event.surface, "prompt":prompt.replace("\n", " ")[:380]}
    options = [[f"choice-{i}", env.CATALOGUES[event.surface][a][1]] for i,a in enumerate(positions)]
    packet = cli.positions(item,{event.surface:{"options":options}})[1]
    # Keep the catalogue public. A common one-step cooldown affects selection only.
    allowed = list(range(len(options)))
    if previous:
        allowed.remove(previous["position"])
    return item, options, packet, allowed


def update_slate(evidence):
    if not 0 < len(evidence) <= SLOTS:
        raise ValueError("outcome ledger exceeds the numerical work allowance")
    slate = np.zeros((SLOTS, FEATURES + 2), np.float32)
    for i, (_, _, packet, position, better) in enumerate(evidence):
        slate[i] = packet[position]
        slate[i, -1] = 2 if better else 1
    return slate.ravel()


class TokenRecent(Baseline):
    """Recency over public description terms, independent of action aliases."""
    def __init__(self):
        super().__init__("recent-token")

    @staticmethod
    def buckets(option):
        return sorted({cli.token_hash(term)%128 for term in cli.tokens(option[1])})

    def feedback(self, item, options, packet, evidence):
        for event in evidence:
            buckets = self.buckets(options[event["index"]])
            self.state *= .92
            self.state[buckets] += (1,event["success"])

    def score(self, item, options, packet):
        result = packet[:len(options),-2].astype(float)
        for i, option in enumerate(options):
            total, correct = self.state[self.buckets(option)].T
            if len(total):
                result[i] += np.mean((2*correct-total)/(1+total))
        return result.tolist()


def simple_policy(arm):
    return TokenRecent() if arm == "recent-token" else Baseline(arm)


def eligible(proof, options):
    order = proof["order"]
    if sorted(order) != list(range(6)):
        raise ValueError("ranking is not a permutation")
    return next(p for p in order if p in options)


def count_storage(folder):
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


def rubric(machine, start, snapshot):
    f = machine.fixture
    if f.surface == "git":
        intact = snapshot["index"][env.KEEP] == start["index"][env.KEEP]
        work_ready = snapshot["work"] == f.request
        index_target = start["index"][env.TARGET] if f.contract else f.request
        indexed = snapshot["index"][env.TARGET] == index_target
        return (int(intact), int(work_ready)+int(indexed), bool(intact and work_ready and indexed))
    kept = [text for name, text in snapshot if name == env.KEEP]
    versions = [text for name, text in snapshot if name == env.TARGET]
    base = [text for name, text in start if name == env.TARGET] if f.contract else []
    goal = sorted([*base, f.request])
    intact = kept == [f.keep] and (not f.contract or Counter(versions) >= Counter(base))
    deviation = sum((Counter(goal)-Counter(versions)).values()) + sum((Counter(versions)-Counter(goal)).values())
    return (int(intact), -deviation, bool(intact and versions == goal))
