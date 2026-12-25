"""Common research-only records. All facts/authority come from the synthetic owner."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Opportunity:
    id: str
    subject: str
    scope: str
    goal: str
    refs: tuple[str, ...]
    value: float
    urgency: float
    helpability: float
    confidence: float
    observed_at: int

@dataclass(frozen=True)
class ConcernEvent:
    ref: str
    at: int
    scope: str
    kind: str
    opportunity: Opportunity | None = None
    target: str | None = None
    outcome: str | None = None

@dataclass(frozen=True)
class Concern:
    id: str
    subject: str
    scope: str
    goal: str
    refs: tuple[str, ...]
    state: str
    priority: float
    attempts: int
    observed_at: int
    last_review: int | None = None

@dataclass(frozen=True)
class Candidate:
    id: str
    concern_id: str
    scope: str
    goal: str
    refs: tuple[str, ...]
    operation: str
    args: tuple[tuple[str,str], ...]
    expected: str
    cost: float
    expires_at: int
