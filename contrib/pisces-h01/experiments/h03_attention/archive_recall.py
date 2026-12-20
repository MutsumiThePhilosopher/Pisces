"""Bounded native history reads for offline current recall nominations."""

from dataclasses import dataclass

from archive_fragments import ArchiveFragments


@dataclass(frozen=True)
class CueScan:
    proposals: tuple[dict, ...]
    pages: int
    exhausted: bool
    partial_records: int


def read_current_seeds(journal, grant, backend, binding, query, *, pages=2, page_bytes=4096):
    """Use the actual signed history reader and its continuation.

    Read only in a disposable identity. A historical match is not a current
    candidate: require the current thread version at collection and return.
    Fragments are nominations only after verified full reassembly; otherwise
    they remain explicit unresolved material.
    """
    from pisces_h01.continuity.recall import experiences
    from pisces_h01.continuity.threads import image_recall_current

    if journal._domain != "synthetic":
        raise ValueError("synthetic history only")
    if type(pages) is not int or not 1 <= pages <= 4:
        raise ValueError("history page limits")
    if type(page_bytes) is not int or not 1024 <= page_bytes <= 8192:
        raise ValueError("history page bytes")
    cursor = {"query": query, "page_bytes": page_bytes}
    seen = {}
    pending = ArchiveFragments()
    for visited in range(1, pages + 1):
        page, refs = experiences(journal, grant, backend, binding, cursor)
        rows = page["revisions"]
        if "fragment" in page:
            whole = pending.append(page, refs)
            if whole is not None:
                rows = [*rows, whole]
        elif pending.step is not None:
            raise ValueError("missing history fragment")
        for row in rows:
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
    return CueScan(out, visited, cursor is None, int(pending.step is not None))
