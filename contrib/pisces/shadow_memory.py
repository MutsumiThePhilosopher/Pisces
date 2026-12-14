"""An isolated, bounded association model trained from adjudicated effects."""

import hashlib
import json
import math

from ledger import encode
from prediction import FOUND, MISSING

FORMAT = "pisces-shadow-rank-one-v1"
RATE = .55
NORM_LIMIT = 2.0


def verified_observation(ledger, candidate, groups):
    row = ledger.db.execute("""
        SELECT subject, observed, body FROM effects JOIN receipts ON receipts.id=effects.candidate
        WHERE effects.candidate=? AND action='check' AND observed IN (?,?)
    """, (candidate, FOUND, MISSING)).fetchone()
    if row is None or row["subject"] not in groups:
        raise ValueError("missing adjudicated feedback in the enrolled fixture")
    receipt = json.loads(row["body"])
    if receipt["status"] != "applied" or receipt["observed"] != row["observed"]:
        raise ValueError("effect and receipt disagree")
    return row["subject"], 1.0 if row["observed"] == FOUND else -1.0


def seal(body):
    return {"body": body, "sha256": hashlib.sha256(encode(body).encode()).hexdigest()}


def checked_body(checkpoint):
    body = checkpoint["body"]
    if seal(body)["sha256"] != checkpoint["sha256"]:
        raise ValueError("shadow checkpoint digest mismatch")
    return body


def probability(score):
    return (1 + max(-1.0, min(1.0, score))) / 2


def update_subject_score(score, target):
    return max(-1.0, min(1.0, score + RATE * (target - score)))


class ShadowMemory:
    def __init__(self, groups):
        self.groups = dict(sorted(groups.items()))
        self.slots = [f"group:{name}" for name in sorted(set(groups.values()))]
        self.slots += [f"subject:{name}" for name in self.groups]
        self.weights = dict.fromkeys(self.slots, 0.0)
        self.used = set()

    def key(self, subject):
        return f"group:{self.groups[subject]}", f"subject:{subject}"

    def score(self, subject):
        return sum(self.weights[slot] for slot in self.key(subject)) / math.sqrt(2)

    def probability(self, subject):
        return probability(self.score(subject))

    def update(self, ledger, candidate):
        if candidate in self.used:
            return False
        subject, target = verified_observation(ledger, candidate, self.groups)
        change = RATE * (target - self.score(subject)) / math.sqrt(2)
        updated = self.weights.copy()
        for slot in self.key(subject):
            updated[slot] += change
        norm = math.hypot(*updated.values())
        if not math.isfinite(norm):
            raise ValueError("non-finite update")
        if norm > NORM_LIMIT:
            updated = {slot: weight * NORM_LIMIT / norm for slot, weight in updated.items()}
        self.weights = updated
        self.used.add(candidate)
        return True

    def checkpoint(self):
        body = {"format": FORMAT, "groups": self.groups.copy(), "weights": self.weights.copy(), "used": sorted(self.used)}
        return seal(body)

    @classmethod
    def restore(cls, checkpoint, groups):
        body = checked_body(checkpoint)
        if body["format"] != FORMAT or body["groups"] != groups:
            raise ValueError("shadow checkpoint feature mismatch")
        memory = cls(groups)
        weights = body["weights"]
        if weights.keys() != memory.weights.keys() or any(type(weight) not in {int, float} for weight in weights.values()):
            raise ValueError("invalid shadow checkpoint weights")
        if not math.hypot(*weights.values()) <= NORM_LIMIT + 1e-9:
            raise ValueError("shadow checkpoint norm is invalid")
        memory.weights = weights.copy()
        memory.used = set(body["used"])
        return memory


class SubjectResidual:
    """Keep the shared prior frozen and bind each new write to its observed subject."""

    format = "pisces-shadow-subject-residual-v1"

    def __init__(self, checkpoint, groups):
        self.base = ShadowMemory.restore(checkpoint, groups)
        self.offsets = dict.fromkeys(self.base.groups, 0.0)
        self.used = set(self.base.used)

    def probability(self, subject):
        return probability(self.base.score(subject) + self.offsets[subject])

    def update(self, ledger, candidate):
        if candidate in self.used:
            return False
        subject, target = verified_observation(ledger, candidate, self.base.groups)
        previous = self.offsets[subject]
        updated = previous + RATE * (target - self.base.score(subject) - previous)
        remaining = max(0.0, NORM_LIMIT ** 2 - sum(value ** 2 for name, value in self.offsets.items() if name != subject))
        limit = math.sqrt(remaining)
        self.offsets[subject] = max(-limit, min(limit, updated))
        self.used.add(candidate)
        return True

    def checkpoint(self):
        return seal({"format": self.format, "base": self.base.checkpoint(), "offsets": self.offsets.copy(),
                     "used": sorted(self.used)})

    @classmethod
    def restore(cls, checkpoint, groups):
        body = checked_body(checkpoint)
        if body["format"] != cls.format:
            raise ValueError("shadow checkpoint feature mismatch")
        memory = cls(body["base"], groups)
        offsets = body["offsets"]
        if (offsets.keys() != memory.offsets.keys() or any(type(value) not in {int, float} for value in offsets.values())
                or not math.hypot(*offsets.values()) <= NORM_LIMIT + 1e-9):
            raise ValueError("invalid subject residual checkpoint")
        memory.offsets = offsets.copy()
        memory.used = set(body["used"])
        return memory
