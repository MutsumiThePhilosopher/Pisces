"""Read-only context projection for offline H03 experiments."""
import json

from native_sources import snapshot
from shadow import encode, project


def render(view, *, workset, focus, election, input_ids, reader_thread, authorized,
           workset_bytes, focus_bytes):
    """Reserve independent budgets for pinned work and thread-local focus.

    Only the current native input and its recorded thread memberships can
    authorize content. Workset and focus are ordered input IDs supplied by the
    fixture, not subject labels inferred from the input text.
    """
    if any(type(n) is not int or n < 2 for n in (workset_bytes, focus_bytes)):
        raise ValueError("layer budgets must fit an empty list")
    authorized = frozenset(authorized)
    sources = snapshot(view, input_ids)
    related = {}
    for root, source in sources.items():
        obs = view.get("inbox", source.input_id, required=True).data["observation"]
        if set(source.domains) <= authorized and reader_thread in obs["threads"]:
            related[source.input_id] = (root, source, obs["content"])
    seen = set()

    def layer(ids, cap):
        rows = []
        for ident in ids:
            if ident not in related:
                continue
            root, source, content = related[ident]
            if root in seen:
                continue
            row = dict(root=root, revision=source.revision, content=content)
            if len(encode([*rows, row])) <= cap:
                rows.append(row)
                seen.add(root)
        return json.loads(encode(rows))

    pinned = layer(workset, workset_bytes)
    local = layer(focus, focus_bytes)
    live = {root: source.revision for root, source, _ in related.values()}
    return dict(workset=pinned, focus=local, broadcast=project(election, authorized, live))
