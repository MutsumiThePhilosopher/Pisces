"""Version 1 of the synthetic Headlong cognition boundary."""

from dataclasses import dataclass


VERSION = 1
SCOPE = "synthetic"


@dataclass(frozen=True)
class Evidence:
    subject: str
    revision: int
    event_id: str

    def to_wire(self):
        return {"subject": self.subject, "revision": self.revision, "event_id": self.event_id}


@dataclass(frozen=True)
class Prediction:
    observation: str
    load_after: int | float
    shadow: dict | None = None


@dataclass(frozen=True)
class Candidate:
    score: int | float
    prediction: Prediction
    tool_revision: int | None = None
    backup_revision: int | None = None

    def to_wire(self):
        result = {"weight": self.score, "predicts": self.prediction.observation, "load_after": self.prediction.load_after,
                  "tool_revision": self.tool_revision}
        if self.backup_revision is not None:
            result["backup_revision"] = self.backup_revision
        if self.prediction.shadow is not None:
            result["shadow"] = self.prediction.shadow
        return result


def version(value):
    """Read both current and previously stored v1 envelopes."""
    wire = value.get("contract_version", VERSION)
    if type(wire) is not int or wire != VERSION:
        raise ValueError(f"unknown Headlong contract version: {wire!r}")
    return wire
