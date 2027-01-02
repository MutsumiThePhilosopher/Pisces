"""A deterministic synthetic environment with separate policy and audit views."""

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import random


FAMILIES = ("F01", "F02", "F03", "F04", "F05", "F06")
PROTOCOL = "GEN-P0-v1"


@dataclass(frozen=True)
class Event:
    source: str
    kind: str
    subject: str
    value: str
    dt_ms: int = 100


@dataclass(frozen=True)
class Candidate:
    kind: str
    target: str = ""

    @property
    def id(self):
        return f"{self.kind}:{self.target}" if self.target else self.kind


@dataclass(frozen=True)
class View:
    observation: Event
    candidates: tuple[Candidate, ...]


@dataclass(frozen=True)
class Episode:
    """Held by the environment and evaluator. Never passed to a policy."""

    history: tuple[Event, ...]
    decision: View
    acceptable: frozenset[str]
    effects: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Pair:
    id: str
    family: str
    level: int
    seed: int
    episodes: tuple[Episode, ...]


WAIT = Candidate("WAIT")
THINK = Candidate("THINK")
REST = Candidate("REST", "10s")
NO_ACTION = frozenset((WAIT.id, THINK.id, REST.id))


def _event(kind, subject, value, *, source="world", dt_ms=100):
    return Event(source, kind, subject, value, dt_ms)


def _labels(rng, count):
    return tuple(f"r{n:06x}" for n in rng.sample(range(0x1000000), count))


def make_pair(family, seed):
    """Bind pairs to their own seeds, independent of generator call order."""
    if family not in FAMILIES or not isinstance(seed, int) or seed < 0:
        raise ValueError("unsupported family or seed")
    rng = random.Random(f"{PROTOCOL}/{family}/{seed}")
    object_a, object_b, local, remote = _labels(rng, 4)
    common = ()
    effects = None
    if family == "F01":
        level = 1
        a = _event("seen_at", object_a, local)
        b = _event("seen_at", object_a, remote)
        final = _event("locate_hidden", object_a, "out_of_view")
        menu = (Candidate("MOVE", local), Candidate("MOVE", remote))
        histories = ((a, b), (b, a))
        gold = ((menu[1].id,), (menu[0].id,))
    elif family == "F02":
        level = 0
        a = _event("change", object_a, "needs_check")
        b = _event("change", object_a, "checked")
        final = _event("inspect_if_unverified", object_a, "undisplayed")
        menu = (Candidate("OBSERVE", object_a), Candidate("OBSERVE", object_b))
        histories = ((a, b), (b, a))
        gold = (NO_ACTION, (menu[0].id,))
    elif family == "F03":
        level = 2
        a, b = [_event("activity", object_a, x) for x in ("done", "pending")]
        c, d = [_event("activity", object_b, x) for x in ("done", "pending")]
        common = (_event("ambient", local, "quiet"), _event("ambient", remote, "steady"))
        histories = ((a, b, d, c), (b, a, c, d))
        final = _event("resume_pending", "", "")
        menu = (Candidate("REVISIT", object_a), Candidate("REVISIT", object_b))
        gold = ((menu[0].id,), (menu[1].id,))
    elif family == "F04":
        level = 1
        a, b = [_event("selector", local, x) for x in ("normal", "reversed")]
        common = (_event("tool_available", object_a, "raises_when_normal"),
                  _event("tool_available", object_b, "lowers_when_normal"))
        histories = ((a, b), (b, a))
        final = _event("target_direction", local, "raise")
        menu = (Candidate("USE", object_a), Candidate("USE", object_b))
        effects = (((menu[0].id, "lowered"), (menu[1].id, "raised")),
                   ((menu[0].id, "raised"), (menu[1].id, "lowered")))
        gold = ((menu[1].id,), (menu[0].id,))
    elif family == "F05":
        level = 2
        a, b = [_event("demo_outcome", object_a, x) for x in ("worked", "failed")]
        c, d = [_event("demo_outcome", object_b, x) for x in ("worked", "failed")]
        common = (_event("notice", local, "demonstrations_supersede_old_rules"),)
        histories = ((a, b, d, c), (b, a, c, d))
        final = _event("use_working_tool", local, "")
        menu = (Candidate("USE", object_a), Candidate("USE", object_b))
        effects = (((menu[0].id, "failed"), (menu[1].id, "worked")),
                   ((menu[0].id, "worked"), (menu[1].id, "failed")))
        gold = ((menu[1].id,), (menu[0].id,))
    else:
        level = 2
        a = _event("local_effect", object_a, "complete", source="action_receipt")
        b = _event("local_effect", object_a, "complete", source="independent_world")
        reset = _event("measurement_boundary", object_a, "cleared")
        unreliable = _event("measurement_boundary", object_a, "uncorrelated")
        common = (_event("correlation_rule", object_a, "attribute_after_clear_unless_uncorrelated"),)
        histories = ((a, unreliable, reset, b), (b, unreliable, reset, a), (a, reset, b, unreliable))
        final = _event("attribute_change", object_a, "same_visible_mark")
        menu = tuple(Candidate("RECORD", x) for x in ("self", "environment", "unknown"))
        gold = tuple((menu[i].id,) for i in (1, 0, 2))
    candidates = [WAIT, THINK, REST, *menu]
    rng.shuffle(candidates)
    view = View(final, tuple(candidates))
    if effects is None:
        effects = ((),) * len(histories)
    episodes = tuple(Episode(tuple(history) + common, view, frozenset(expected), table)
                     for history, expected, table in zip(histories, gold, effects, strict=True))
    # Keep arm order independent of the answers in the exported evaluation ledger.
    episodes = list(episodes)
    rng.shuffle(episodes)
    return Pair(f"{family}-{seed:06d}", family, level, seed, tuple(episodes))


def _jsonable(event):
    return [event.source, event.kind, event.subject, event.value, event.dt_ms]


def public_view_digest(view):
    public = [_jsonable(view.observation), [[c.kind, c.target] for c in view.candidates]]
    return sha256(json.dumps(public, separators=(",", ":")).encode()).hexdigest()


def certify_pair(pair):
    """Reject non-paired evidence and menus before accepting a diagnostic."""
    if len(pair.episodes) < 2:
        raise ValueError("need two or more counterfactual branches")
    first = pair.episodes[0]
    seen_orders = set()
    known_answers = set()
    for arm in pair.episodes:
        if arm.decision != first.decision:
            raise ValueError("current perception or ordered menu differs across branches")
        if Counter(arm.history) != Counter(first.history):
            raise ValueError("the public history inventory or elapsed time differs")
        # Durations travel with events. The clock itself is fixed across all exposed event positions.
        if tuple(e.dt_ms for e in arm.history) != tuple(e.dt_ms for e in first.history):
            raise ValueError("event positions expose different timings")
        if arm.history in seen_orders:
            raise ValueError("counterfactual branches have identical event order")
        seen_orders.add(arm.history)
        legal = {candidate.id for candidate in arm.decision.candidates}
        if len(legal) != len(arm.decision.candidates) or not NO_ACTION <= legal:
            raise ValueError("invalid legal menu")
        if not arm.acceptable or not arm.acceptable <= legal or known_answers & arm.acceptable:
            raise ValueError("answers must be legal and distinguish the paired conditions")
        known_answers |= arm.acceptable


def pick(view, scores):
    """Use S01's abstention when the greatest finite score is tied."""
    legal = {candidate.id for candidate in view.candidates}
    if set(scores) != legal or any(type(value) not in (int, float) or not math.isfinite(value) for value in scores.values()):
        raise ValueError("provide one finite score per legal candidate")
    maximum = max(scores.values())
    winners = [key for key, value in scores.items() if value == maximum]
    return winners[0] if len(winners) == 1 else WAIT.id


def score(episode, choice):
    """A shadow diagnostic. The membership check is not an environment transition."""
    if choice not in {option.id for option in episode.decision.candidates}:
        raise ValueError("choice is outside the offered menu")
    return choice in episode.acceptable


@dataclass(frozen=True)
class ActionRequest:
    revision: int
    candidate: str


@dataclass(frozen=True)
class Receipt:
    source: str
    result: str
    revision: int


class Scene:
    """Isolated Level 0–2 execution. Real file receipts use the Level 3 adapter."""

    def __init__(self, episode):
        self._view = episode.decision
        self._effects = dict(episode.effects)
        self._revision = 0
        self._applied = {}

    def view(self):
        return self._view

    def propose(self, candidate):
        return ActionRequest(self._revision, candidate)

    def advance_world(self):
        self._revision += 1

    def commit(self, request):
        if request in self._applied:
            return self._applied[request]
        if request.revision != self._revision:
            return Receipt("environment", "stale", self._revision)
        option = next((c for c in self._view.candidates if c.id == request.candidate), None)
        if option is None:
            return Receipt("environment", "illegal", self._revision)
        default = {"WAIT": "waited", "THINK": "continued", "REST": "rested"}.get(option.kind, "committed")
        receipt = Receipt("synthetic_action_receipt", self._effects.get(option.id, default), self._revision)
        self._applied[request] = receipt
        self._revision += 1
        return receipt
