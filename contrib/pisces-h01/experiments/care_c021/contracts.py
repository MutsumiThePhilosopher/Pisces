"""Typed synthetic records; real semantic extraction and authentication remain external."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Episode:
    ref: str
    scope: str
    facts: tuple[tuple[str, str], ...]
    goal: str | None
    outcome: bool | None

@dataclass(frozen=True)
class Case:
    scope: str
    facts: tuple[tuple[str, str], ...]
    goal: str | None
    evidence_refs: tuple[str, ...]

@dataclass(frozen=True)
class Finding:
    status: str
    score: float
    refs: tuple[str, ...]
    reason: str
