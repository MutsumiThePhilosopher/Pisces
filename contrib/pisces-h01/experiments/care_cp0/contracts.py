"""Narrow research interfaces; all records derive from authorized synthetic events."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Observation:
    ref: str
    subject: str
    scope: str
    at: int
    key: str
    value: str | None
    kind: str = 'observe'
    target_ref: str | None = None
    valid_until: int | None = None
    source: str = 'user'
    confidence: float = 1.0

@dataclass(frozen=True)
class Belief:
    subject: str
    scope: str
    key: str
    value: str | None
    status: str
    evidence_refs: tuple[str, ...]
    confidence: float
    observed_at: int
    valid_until: int | None = None

@dataclass(frozen=True)
class Snapshot:
    subject: str
    scope: str
    now: int
    beliefs: tuple[Belief, ...]
    visible_events: tuple[Observation, ...]

@dataclass(frozen=True)
class Gap:
    id: str
    subject: str
    scope: str
    key: str
    question: str
    evidence_refs: tuple[str, ...]
    reason: str
    information_value: float
    alternatives: tuple[str, ...] = ()
