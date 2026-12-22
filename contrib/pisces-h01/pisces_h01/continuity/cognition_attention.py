"""Local codelets and bounded attention. Journal and effects remain external."""
from copy import deepcopy
from dataclasses import dataclass
import json
from math import isfinite


def charge(items):
    return len(json.dumps(items, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":"), allow_nan=False).encode())


@dataclass(frozen=True)
class Codelet:
    name: str
    kinds: frozenset

    def propose(self, agenda, snapshot):
        return tuple(deepcopy(c) for c in agenda if c["kind"] in self.kinds
                     and all(r in snapshot for r in c["refs"]))


DEBT_DUE = 3
DEBT_CAP = 32


def lane(card):
    kind=card["kind"]
    if kind in ("explore","reflect"):
        kind="reflection"
    elif kind in ("belief","forecast","contradiction","prediction_error",
                  "prediction_confirmation","coverage_gap","impression"):
        kind="world"
    return kind+":"+ ",".join(sorted(card["scope"]))


def select(wait_age, candidates, *, trusted_refs, slots, bytes_budget, lane_age=None, native=None,
           presented=()):
    """Select independent groups with the same evidence scope."""
    # A signed workspace update can atomically publish unrelated conclusions.
    # Row coordinates are supplied by the verified owner, never by a card.
    def origins(card):
        row=(native or {}).get(card["id"])
        return (("workspace",row["id"],row["ref"]),) if row else card["refs"]
    if type(slots) is not int or slots < 0 or type(bytes_budget) is not int or bytes_budget < 0:
        raise ValueError("invalid board budget")
    seen, groups, reasons = set(), {}, {}
    for c in candidates:
        ident = c["id"]
        if ident in seen:
            raise ValueError("duplicate candidate ID")
        seen.add(ident)
        refs, scope = tuple(c["refs"]), tuple(sorted(set(c["scope"])))
        if (not scope or not refs or not all(r in trusted_refs for r in refs)
                or not isfinite(c["priority"])):
            reasons[ident] = "ineligible"
            continue
        question = c.get("question")
        group = (scope, question) if question else (scope, None, ident)
        groups.setdefault(group, []).append(c)
    ranked = []
    for group, pool in groups.items():
        ordered = sorted(pool, key=lambda c: (
            -c["priority"], -wait_age.get(c["id"], 0), c["id"]))
        independent, roots = [], set()
        for c in ordered:
            if roots.intersection(origins(c)):
                reasons[c["id"]] = "same_evidence"
                continue
            roots.update(origins(c))
            independent.append(c)
        top = independent[0]
        ranked.append((top["priority"], max(wait_age.get(c["id"], 0) for c in independent),
                       top["id"], group[0], independent))
    ranked.sort(key=lambda a: (-a[0], -a[1], a[2]))
    age=lane_age or {}
    due,eligible={},set()
    # Only one group per overdue lane is promoted. Ordinary score still
    # allocates the remaining slots; a group too large at baseline cannot
    # acquire debt by repeatedly asking for impossible capacity.
    for score,wait,ident,scope,group in ranked:
        if len(group)>slots or charge(group)>bytes_budget:
            continue
        for card in group:
            # Cold reconstruction still needs current evidence. Only a
            # waiting, unseen card can earn or collect a lane's priority.
            if card["id"] in presented:
                continue
            code=lane(card)
            eligible.add(code)
            if age.get(code,0)>=DEBT_DUE:
                due.setdefault(code,ident)
    priorities={}
    for code,ident in due.items():
        priorities[ident]=max(priorities.get(ident,0),age[code])
    ranked.sort(key=lambda a:(-priorities.get(a[2],0),-a[0],-a[1],a[2]))
    selected, broadcasts, claimed = [], [], {}
    for _, _, _, scope, group in ranked:
        occupied = claimed.setdefault(scope,set())
        independent = []
        for c in group:
            if occupied.intersection(origins(c)):
                reasons[c["id"]] = "same_evidence"
            else:
                independent.append(c)
        if not independent:
            continue
        if len(selected) + len(independent) <= slots and charge(selected + independent) <= bytes_budget:
            selected.extend(independent)
            broadcasts.append(dict(scope=scope, cards=tuple(deepcopy(independent))))
            reasons.update((c["id"], "selected") for c in independent)
            occupied.update(r for c in independent for r in origins(c))
        else:
            reasons.update((c["id"], "capacity") for c in independent)
    waiting = {i: min(1024, wait_age.get(i, 0) + 1) for i, reason in reasons.items()
               if reason in ("same_evidence", "capacity")}
    return dict(broadcasts=broadcasts, waiting=waiting, decisions=reasons,
                eligible=sorted(eligible), served=sorted({lane(card) for card in selected}))


def fanout(selection, subscribers):
    """Plan deliveries to authorized readers; never mark them presented."""
    return {who: tuple(deepcopy(group) for group in selection["broadcasts"]
                       if set(group["scope"]) <= set(authorized))
            for who, authorized in subscribers.items()}
