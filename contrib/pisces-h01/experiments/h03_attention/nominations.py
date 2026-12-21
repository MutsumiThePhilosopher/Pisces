"""Producer-local versions for the offline attention board; no runtime registration."""

import json
from dataclasses import dataclass
from hashlib import sha256
from math import isfinite

from shadow import Unit, encode, fingerprint, select


@dataclass(frozen=True)
class EvidenceHead:
    revision: int
    domains: tuple[str,...]


@dataclass(frozen=True)
class Proposal:
    id: str
    # (authoritative root, version, local interpretation); text can never grant scope.
    claims: tuple[tuple[str,int,object],...]
    priority: float
    parent: str | None = None


@dataclass(frozen=True)
class Selection:
    generation: int
    producer_versions: tuple
    digest: str
    decision: dict


class Nominations:
    """Producers submit changes independently; a reader never calls a producer."""
    def __init__(self, producers):
        valid={"perception","recall","continuation"}
        if not producers or any(lane not in valid for lane in producers.values()):
            raise ValueError("invalid producer registration")
        self._lanes=dict(producers)
        self._state={}
        self._elections={}

    def update(self, producer, revision, proposals):
        if producer not in self._lanes or type(revision) is not int or revision<1:
            raise ValueError("invalid producer revision")
        old=self._state.get(producer)
        if old and revision<=old[0]:
            raise ValueError("stale producer revision")
        proposals=tuple(proposals)
        keys=set()
        for p in proposals:
            if (type(p) is not Proposal or not p.id or p.id in keys or not p.claims
                    or not isfinite(p.priority)
                    or any(not root or type(v) is not int or v<1 for root,v,_ in p.claims)):
                raise ValueError("invalid proposal")
            keys.add(p.id)
        if any(p.parent and p.parent not in keys for p in proposals):
            raise ValueError("unbound optional material")
        frozen=tuple((p.id, tuple((root,v,encode(body)) for root,v,body in p.claims),
                      p.priority,p.parent) for p in sorted(proposals,key=lambda p:p.id))
        self._state[producer]=(revision,frozen)

    def elect(self, generation, heads, *, slots, byte_cap, debt=None, candidate_debt=None):
        if type(generation) is not int or generation<1 or (
                self._elections and generation<max(self._elections)):
            raise ValueError("stale selection generation")
        units,cards=[],[]
        live={root:h.revision for root,h in heads.items()}
        for producer,(rev,proposals) in sorted(self._state.items()):
            for name,claims,priority,parent in proposals:
                verified=[heads.get(root) for root,_,_ in claims]
                if not all(h and h.revision==row[1] for h,row in zip(verified,claims)):
                    continue
                domains=tuple(sorted({d for h in verified for d in h.domains}))
                if not domains:
                    continue
                uid=fingerprint([producer,name])
                subset=[dict(id=fingerprint([producer,name,i]),refs=[root],scope=domains,
                             body=json.loads(body))
                        for i,(root,_,body) in enumerate(claims)]
                cards.extend(subset)
                refs=tuple(sorted({(root,v) for root,v,_ in claims}))
                units.append(Unit(uid,tuple(x["id"] for x in subset),domains,refs,
                    self._lanes[producer],priority,fingerprint([producer,parent]) if parent else None,
                    fingerprint(subset)))
        versions=tuple((p,rev) for p,(rev,_) in sorted(self._state.items()))
        decision=select(cards,units,live,slots=slots,byte_cap=byte_cap,debt=debt,candidate_debt=candidate_debt)
        packed=encode([generation,versions,decision])
        root=sha256(packed).hexdigest()
        if generation in self._elections and root!=self._elections[generation]:
            raise ValueError("generation has a different election")
        self._elections[generation]=root
        return Selection(generation,versions,root,decision)
