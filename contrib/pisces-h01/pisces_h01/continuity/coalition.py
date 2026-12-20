"""Analyze an authorized ranking trace offline; never select or broadcast."""
from collections import Counter
from itertools import combinations
from math import isfinite

# These reasons passed the workspace content checks. The caller must also
# already have permission to inspect the ranking trace for this identity.
_ELIGIBLE = {"selected", "retained", "capacity", "token_limit"}


def shadow_coalitions(ordered, *, exclude_refs=(), width=32, weight=0.25):
    """Propose bounded pairs with different kinds and one identical source.

    Accept actual Workspace.refresh ranked facts (with a 'source' field).
    Preserve their order as the control; proposed IDs never enter the runtime.
    """
    if type(width) is not int or not 2 <= width <= 64 or not 0 <= weight <= 1:
        raise ValueError("invalid shadow ranking budget")
    ignored = frozenset(exclude_refs)
    rows = []
    for row in ordered:
        if row["reason"] not in _ELIGIBLE or not isfinite(row["score"]):
            continue
        rows.append(row)
        if len(rows) == width:
            break
    degree = Counter(row["source"] for row in rows if row.get("source"))
    proposals = []
    for left, right in combinations(rows, 2):
        source = left.get("source")
        if (left["id"] == right["id"] or left["kind"] == right["kind"]
                or not source or source in ignored or source != right.get("source")):
            continue
        score = max(left["score"], right["score"]) + weight / (degree[source] - 1)
        proposals.append(dict(ids=sorted((left["id"], right["id"])), score=score,
                              link="same_source"))
    proposals.sort(key=lambda row: (-row["score"], row["ids"]))
    return {"baseline": [row["id"] for row in rows], "proposals": proposals[:width]}


def source_bonuses(ordered, *, exclude_refs=(), weight=.25):
    """One bounded preference per independently scoped source.

    Multiple representations of a source are not independent votes. Keep only
    the highest ranked candidate for each kind and boost the top cross-kind
    pair once. No member can receive a second boost from alias multiplicity.
    """
    ignored = frozenset(exclude_refs)
    groups = {}
    for row in ordered:
        source = row.get("source")
        if not source or source in ignored or not isfinite(row["score"]):
            continue
        representatives = groups.setdefault((source, row["scope"]), {})
        representatives.setdefault(row["kind"], row)
    bonus = {}
    for reps in groups.values():
        if len(reps) < 2:
            continue
        # Input is the baseline order, including age and live-item tie breaks.
        for row in list(reps.values())[:2]:
            bonus[row["id"]] = weight
    return bonus
