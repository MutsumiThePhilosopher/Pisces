"""Bounded native history reads for offline current recall nominations."""

from dataclasses import dataclass


@dataclass(frozen=True)
class CueScan:
    proposals: tuple[dict, ...]
    pages: int
    exhausted: bool
    partial_records: int


def read_current_seeds(journal, grant, backend, binding, query, *, pages=2):
    """Use the actual signed history reader and its continuation.

    Read only in a disposable identity. A historical match is not a current
    candidate: require the current thread version at collection and return.
    Fragments remain explicit unresolved material rather than compressing an
    incomplete entry or attaching a current-source label to it.
    """
    from pisces_h01.continuity.recall import experiences
    from pisces_h01.continuity.threads import image_recall_current

    if journal._domain != "synthetic":
        raise ValueError("synthetic history only")
    if type(pages) is not int or not 1 <= pages <= 4:
        raise ValueError("history page limits")
    cursor = {"query": query}
    seen = {}
    fragments = 0
    for visited in range(1, pages + 1):
        page, refs = experiences(journal, grant, backend, binding, cursor)
        fragments += int("fragment" in page)
        for row in page["revisions"]:
            ref, thread = row["step"], row["thread"]
            if ref not in refs or not image_recall_current(journal, ref, thread, backend.domains):
                continue
            note = next(
                (row["material"][name] for name in ("note", "page", "draft", "position")
                 if isinstance(row["material"].get(name), str) and row["material"][name].strip()),
                None,
            )
            if note:
                seen[ref] = {"ref": ref, "kind": "workset", "thread": thread, "text": note,
                             "version": row["version"], "status": "active"}
        cursor = page.get("next")
        if not cursor:
            break
    out = tuple(row for ref, row in seen.items()
                if image_recall_current(journal, ref, row["thread"], backend.domains))
    return CueScan(out, visited, cursor is None, fragments)
