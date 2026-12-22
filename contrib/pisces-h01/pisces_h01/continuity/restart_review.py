"""Individual operator approvals for specific output-free Terra requests.

Only hashes of immutable evidence. An entry neither starts a process nor
creates a budget. A new review must not alter any earlier validity interval.
"""
from dataclasses import dataclass

from ..codec import hashed

ALLOW = "reviewed-response-same-funds"
NOTES_ALLOW = "reviewed-notes-same-window"
JOIN_ALLOW = "reviewed-inbox-same-window"
JOIN_MODE = "pisces.research-inbox/1"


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


NOTES = Review(
    generation=76, epoch=34, closed=1797913241, authorized=1797931981,
    until=1797948000, prior_holds=4,
    parent="1c3adecb8dcbc1982a902ef162355dfb934f67bbc30cf0f5c13c9ccdab20e20c",
    outer="e3cf56f48e9940f3dd2f383725b469aba9b233605a7f4879f7618d28325e2e6e",
    anchor="c19044374972736c7d7ff5b01e0081b66c690e72d4eaf3e5c60ea0aa2ab8452b",
    receipt="a832ff18577657852d8adbb16b9e28357eb7d418413483fba4c007aecba59f70",
    proof="91e1010ff25ce33bdfe0fd9ae769ae281bcbaaee403c4d3d3cae31d052a9aebf",
)


JOIN = Review(
    generation=77, epoch=35, closed=1797939563, authorized=1797942578,
    until=1797948000, prior_holds=5,
    parent="93c703f4e1dc085a7a11ed7449b80c9aab1316fb137279b3095e56fab4a94047",
    outer="11304dd3ab0e4d4643ec29c24b9ed264ec7ba15a92a89ce071e7449d8edda64e",
    anchor="30b5427424bd238f63b6dc0a10cea51e311ff46947b4b7f2cd3df288bd035cae",
    receipt="772122098ebc089b0fdb1d0061f0652b4b3d8066fd24938f9ae6de549c47aae6",
    proof="e3ce4a1ecd376354f549faeabcc90481d0d1a017290539f08c40ae859545e0a9",
)


def for_terms(obj):
    if obj.get("allow") == JOIN_ALLOW:
        if (type(obj.get("generation")) is int and obj["generation"] == JOIN.generation
                and obj.get("reviewed") == JOIN.proof and obj.get("agency") == JOIN_MODE):
            return JOIN
        return None
    if obj.get("allow") == NOTES_ALLOW:
        if (type(obj.get("generation")) is int and obj["generation"] == NOTES.generation
                and obj.get("reviewed") == NOTES.proof):
            return NOTES
        return None
    if obj.get("allow") != ALLOW or type(obj.get("generation")) is not int:
        return None
    return next((a for a in APPROVED if obj["generation"] == a.generation
                 and obj.get("reviewed") == a.proof), None)


def for_proof(proof):
    if isinstance(proof, dict) and proof.get("notes") is True:
        if (proof.get("receipt") == NOTES.receipt and proof.get("epoch") == NOTES.epoch
                and hashed(proof) == NOTES.proof):
            return NOTES
        return None
    if not isinstance(proof, dict) or proof.get("responder") is not True:
        return None
    fingerprint = hashed(proof)
    return next((a for a in (*APPROVED, JOIN) if fingerprint == a.proof
                 and proof.get("receipt") == a.receipt and proof.get("epoch") == a.epoch), None)
