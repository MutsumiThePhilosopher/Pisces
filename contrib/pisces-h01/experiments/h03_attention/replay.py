"""Deterministic synthetic event replay. Only verified receipts affect fairness."""

from dataclasses import dataclass
from typing import Mapping

from receipts import Receipts, Stale
from shadow import project, select


@dataclass(frozen=True)
class Presentation:
    consumer: str
    authorized: tuple
    live_at_admission: Mapping | None = None


@dataclass(frozen=True)
class Frame:
    cards: tuple
    units: tuple
    live: Mapping
    slots: int
    byte_cap: int
    deliveries: tuple[Presentation,...] = ()


def run(frames, journal, realm, *, initial_generation=0):
    """One synthetic writer; cold replay uses a newly allocated audit journal."""
    debt, history = {}, []
    for generation, frame in enumerate(frames,initial_generation+1):
        decision = select(frame.cards,frame.units,frame.live,slots=frame.slots,
                          byte_cap=frame.byte_cap,debt=debt)
        binding = journal.put(realm,generation,decision)
        served = set()
        observed, withheld = [], []
        for event in frame.deliveries:
            live = frame.live if event.live_at_admission is None else event.live_at_admission
            projection = project(decision,event.authorized,frame.live)
            try:
                _, first = journal.acknowledge(realm,generation,decision,event.consumer,
                      authorized=event.authorized,live=live,observed=projection)
            except Stale:
                withheld.append(event.consumer)
                continue
            if first:
                observed.append(event.consumer)
                served.update((tuple(g["scope"]),g["lane"]) for g in projection if not g["parent"])
        eligible={(tuple(scope),lane) for scope,lane in decision["eligible"]}
        # No presentation opportunity means no scheduler service elapsed.
        # Two consumers of one version still count as one opportunity.
        if observed:
            debt={k:0 if k in served else min(32,debt.get(k,0)+1) for k in eligible}
        history.append(dict(version=generation,digest=binding,
            selected=[g["id"] for g in decision["selected"]],
            presented=sorted(observed),withheld=sorted(withheld),
            debt=sorted((scope,lane,value) for (scope,lane),value in debt.items())))
    return history
