"""Offline candidate window: count useful authorized worksets, not blank rows."""
from heapq import nlargest

FIELDS = ("note", "page", "draft", "position")


def useful_worksets(journal, authorized, *, count=96):
    """Select only rows which can nominate material; the native read still rechecks scope."""
    if type(count) is not int or not 1 <= count <= 96:
        raise ValueError("invalid workset count")
    scope = frozenset(authorized)

    def eligible(workset):
        if not set(workset.domains) <= scope:
            return False
        material = workset.data["material"]
        if not material.get("impression") and not any(
            isinstance(material.get(field), str) and material[field].strip() for field in FIELDS
        ):
            return False
        thread = journal.detail(workset.ref)["facts"]["thread"]
        return not journal.get("followup", thread)

    rows = (w for w in journal.items("workset").values() if eligible(w))
    return nlargest(count, rows, key=lambda w: journal.events[w.ref]["seq"])
