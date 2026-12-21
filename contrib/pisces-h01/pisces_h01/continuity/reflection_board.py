"""OWL GWT nominations scoped to the existing monolith workspace.

Only coordinates and a bounded typed proposal are ranked. No original, web,
or correspondence body travels on this path. An elected proposal is verified
again before changing its owning thread. No model call occurs here.
"""

from dataclasses import asdict

from ..codec import key
from . import cognition_motivation as motivation
from .grounded_motivation import observation


def valid_feedback(gate, ref, allowed):
    if gate.native_reflections:
        from .native_reading import current

        return current(gate.j, ref, allowed)
    return bool(observation(gate.j, ref, allowed))


def value(proposal):
    item = asdict(proposal)
    item["refs"] = list(proposal.refs)
    return item


def nominations(board, now):
    from .workspace import optional

    j, g = board.j, board.g
    loop = g.image_cognition
    allowed = set(g.grant.backends[g.grant.primary].domains)
    result = []

    def append(kind, target, refs, data, score, expiry=None):
        item = optional(kind, data, refs, j.events[refs[0]]["ingested"], score)
        item.update(
            id=key("common-native", kind, target), target=target, expires_at=expiry
        )
        result.append(item)

    with j._mutex:
        # Give recent non-correspondence input precedence without making it a
        # source of new authority. Real DMs use the existing foreground path.
        for ident, head in reversed(tuple(j.items("stream").items())):
            if len(result) >= 4:
                break
            if (
                head.data.get("phase") not in ("final", "edited")
                or not set(head.domains) <= allowed
            ):
                continue
            row = j.get("inbox", head.data["id"])
            if not row or not set(row.domains) <= allowed:
                continue
            obs = row.data["observation"]
            expiry = row.data["received"] + g.cfg.fresh_ms
            if obs["source"] != "paired.dm" and obs["threads"] and expiry > now:
                append(
                    "common_observation",
                    ident,
                    [row.ref],
                    {"pending": True},
                    0.95,
                    expiry,
                )
        for _, state, t, proposal in loop.idle_candidates():
            w = j.get("workset", proposal.thread)
            if (
                not w
                or not set(w.domains + t.domains) <= allowed
                or not loop.fresh_refs(proposal.refs, allowed)
            ):
                continue
            refs = list(dict.fromkeys([w.ref, *proposal.refs, t.ref]))
            score = motivation.interest(
                state, proposal, valid=lambda ref: valid_feedback(g, ref, allowed)
            )
            append("common_reflection", proposal.thread, refs, value(proposal), score)
    return result


def selected_reflection(board, proposal):
    """Verify identity, sources and owners of a still-elected nomination."""
    j = board.j
    tid = proposal.thread
    ident = key("common-native", "common_reflection", tid)
    selected = j.get("cursor", "board")
    if not selected or ident not in selected.data["selected"]:
        return False
    row = j.get("workspace", ident)
    if not row or not board.alive(row, ident):
        return False
    allowed = set(board.g.grant.backends[board.g.grant.primary].domains)
    item = row.data["content"]
    t, w = j.get("thread", tid), j.get("workset", tid)
    return bool(
        t
        and w
        and t.data["state"] == "dormant"
        and not t.data["waiting"]
        and not j.get("migration", tid)
        and not j.get("followup", tid)
        and set(row.domains + t.domains + w.domains) <= allowed
        and item["kind"] == "common_reflection"
        and item["target"] == tid
        and item["data"] == value(proposal)
        and item["refs"] == list(dict.fromkeys([w.ref, *proposal.refs, t.ref]))
        and board.g.image_cognition.fresh_refs(proposal.refs, allowed)
    )
