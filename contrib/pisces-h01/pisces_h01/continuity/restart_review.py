"""Individual operator approvals for a failed, output-free paired response.

Only hashes of immutable evidence. An entry neither starts a process nor
creates a budget. A new review must not alter any earlier validity interval.
"""
from dataclasses import dataclass

from ..codec import hashed

ALLOW = "reviewed-response-same-funds"


@dataclass(frozen=True)
class Review:
    generation: int
    epoch: int
    closed: int
    authorized: int
    until: int
    prior_holds: int
    parent: str
    outer: str
    anchor: str
    receipt: str
    proof: str


APPROVED = (
    Review(
        generation=74, epoch=32, closed=1797859793, authorized=1797904047,
        until=1797948000, prior_holds=3,
        parent="adfba7dff6a6d008baeec35e859578b6395881c3406b2f556a5a090fb8a5c7de",
        outer="43ed875ca52a3fb7815ea9409ae50cc4b219711d2a9b7a9b2b6dcd71254e0fa4",
        anchor="afba3d6ab3a76f6b9713bebc56745a0e705cf3be19bfbacec3b70af7d06e0bbc",
        receipt="9daf71f357af9cac75702c79a18fd2c75c8c085f1b639de1942433cc745f58f6",
        proof="7a00e43e3ccd0126d3495cb9439182b2e69636c3645a2fcead07bc13bd7ad069",
    ),
)


def for_terms(obj):
    if obj.get("allow") != ALLOW or type(obj.get("generation")) is not int:
        return None
    return next((a for a in APPROVED if obj["generation"] == a.generation
                 and obj.get("reviewed") == a.proof), None)


def for_proof(proof):
    if not isinstance(proof, dict) or proof.get("responder") is not True:
        return None
    fingerprint = hashed(proof)
    return next((a for a in APPROVED if fingerprint == a.proof
                 and proof.get("receipt") == a.receipt and proof.get("epoch") == a.epoch), None)
