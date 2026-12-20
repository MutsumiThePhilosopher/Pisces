"""Audit shadow frames against what the real native adapter actually saw."""
from framing import pack
from native_sources import observed, shown_groups, snapshot


def audit(view, request, layers, sources, *, byte_cap):
    """Require exact live evidence and adapter receipts before crediting a frame.

    This read-only audit must run after native presentation; it neither claims
    to alter the compiler's request nor counts a partial native group as whole.
    """
    current = snapshot(view, [s.input_id for s in sources.values()])
    sources = {root: source for root, source in sources.items() if current.get(root) == source}
    visible = {root for root, source in sources.items() if observed(view, request, (source,))}
    proved = {ident for ident, _ in shown_groups(view, request, layers["broadcast"], sources)}

    def presented(rows):
        return [row for row in rows if row["root"] in visible
                and sources[row["root"]].revision == row["revision"]]

    return pack(dict(workset=presented(layers["workset"]), focus=presented(layers["focus"]),
                     broadcast=[g for g in layers["broadcast"] if g["id"] in proved]),
                byte_cap=byte_cap)
