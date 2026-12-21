"""Synthetic Beta.3 policy: bind compute to an actual local check requirement."""

from dataclasses import dataclass, replace
from unittest.mock import patch


@dataclass(frozen=True)
class Check:
    ids: tuple
    threshold: int
    dependency: str


@dataclass(frozen=True)
class Route:
    invocation: object
    need: object
    reason: str


def requirement(first, second, threshold):
    """Pure local admissibility of the fixture's reconciliation operation."""
    if any(type(value) is not int for value in (first, second, threshold)):
        raise ValueError("integer fixture measurement required")
    conflict = (first >= threshold) != (second >= threshold)
    if conflict:
        return ("text", "typed_tools"), "contradictory_measurements"
    return ("text",), "agreement_summary"


def plan(gate, inv, check):
    """Use signed structured measurements, never task wording, to choose a lane.

    Fixture policy: agreeing observations can be summarized. Opposite sides
    of an operator's predeclared cutoff require a typed reconciliation step.
    This plans a capability, not correctness, and never performs the check.
    """
    from pisces_h01.codec import Rejected, fields, key, parse, require, unique_ids
    from pisces_h01.continuity.cognition_compute import ComputeNeed, capability_evidence
    from pisces_h01.continuity.sessions import session_key
    from pisces_h01.continuity.threads import Threads

    j = gate.j
    require(j._domain == gate.grant.purpose == "synthetic"
            and gate.cfg.image_cognition and inv.role == "monolith", "pilot_scope")
    require(type(check) is Check and type(check.threshold) is int
            and check.dependency in inv.depends and type(check.ids) is tuple and len(check.ids) == 2, "pilot_check")
    unique_ids(list(check.ids), 2)

    with j._mutex:
        t, w = Threads(j).get(inv.thread)
        scopes = set(t.domains + w.domains) | set(inv.domains) | {j._domain}
        for ref in inv.sources:
            if ref in j.events:
                scopes.update(j.events[ref]["domains"])
        measures, authorities, scopes_of_sources, evidence = [], set(), set(), []
        for ident in check.ids:
            r = j.get("inbox", ident, required=True)
            obs = r.data["observation"]
            tip = j.get("stream", key("segment", obs["source"], obs["segment"]), required=True)
            require(tip.data["id"] == ident and obs["phase"] in ("final", "edited")
                    and inv.thread in obs["threads"] and check.dependency in obs["effects"],
                    "pilot_stale_input")
            item = fields(parse(obs["content"], 256), ("instrument", "value"))
            require(type(item["instrument"]) is str and item["instrument"]
                    and type(item["value"]) is int, "pilot_measurement")
            measures.append((item["instrument"], item["value"]))
            authorities.add(obs["source"])
            scopes_of_sources.update(r.domains)
            evidence.append(r.ref)
        require(len(authorities) == 2 and len(set(evidence)) == 2 and measures[0][0] == measures[1][0], "pilot_independent")
        require(scopes_of_sources <= scopes, "pilot_source_scope")
        required, reason = requirement(measures[0][1], measures[1][1], check.threshold)
        versions = gate.inbox.deps.snapshot((check.dependency,))
        need = ComputeNeed(required=required, evidence=tuple(evidence),
                           versions=tuple(versions.items()))
        require(not j.get("migration", inv.thread), "pilot_session_migration")
        old = j.get("session", session_key(inv.thread, inv.role))
        pinned = old.data["provider"] if old else inv.preferred_backend
        require(not pinned or inv.preferred_backend in (None, pinned), "compute_route_owner")
        lanes = gate.ledger.report()["providers"]
        require(gate.ledger.remaining() > 0 and not gate.ledger.pending(), "compute_budget")
        choices = []
        for name, lane in lanes.items():
            if (pinned and name != pinned) or lane["left"] <= 0:
                continue
            try:
                profile = gate.sessions.check(name, inv.role, scopes)
            except Rejected:
                continue
            adapter = gate.providers[name]
            if adapter.external is False and set(required) <= capability_evidence(profile, adapter):
                choices.append((name, lane["left"]))
        require(choices, "pilot_no_capable_lane")
        selected = min(choices, key=lambda x: (-x[1], x[0] != gate.grant.primary, x[0]))[0]
        return Route(replace(inv, preferred_backend=selected), need, reason)


async def submit(gate, route):
    """Run through native owner binding and recheck the exact plan at admission."""
    from pisces_h01.codec import require
    from pisces_h01.continuity import cognition_compute as compute

    require(gate.j._domain == gate.grant.purpose == "synthetic", "pilot_scope")
    require(gate.inbox.deps.valid(dict(route.need.versions)), "compute_evidence_stale")
    inv = route.invocation
    admit = compute.admit

    def guarded(g, actual, packet, ordinary):
        result = admit(g, actual, packet, ordinary)
        if g is gate and (actual.thread, actual.role, actual.segment) == (inv.thread, inv.role, inv.segment):
            extra = admit(g, actual, packet, route.need)
            require(extra.provider == inv.preferred_backend, "pilot_route_changed")
        return result

    # Single isolated test gate/process only. Native dispatch has no retry here.
    with patch.object(compute, "admit", guarded):
        return await gate.submit(inv)
