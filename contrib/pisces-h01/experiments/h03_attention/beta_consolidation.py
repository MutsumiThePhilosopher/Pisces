"""Offline Beta.1 selective consolidation over signed H03 worksets."""

from dataclasses import dataclass

MATERIAL = ("note", "page", "draft", "position")


@dataclass(frozen=True)
class Reading:
    ref: str
    version: int
    text: str
    corrects: tuple


def source_text(material):
    return next((material[k] for k in MATERIAL if material.get(k)), None)


def collect(gate, request, expected, receipt):
    from pisces_h01.codec import require
    from pisces_h01.continuity.threads import (
        Threads,
        image_impression_sources,
        impression_stale,
    )

    j = gate.j
    require(j._domain == gate.grant.purpose == "synthetic", "beta_synthetic_only")
    unit = j.get("unit", request, required=True).data
    require(
        unit["state"] == "completed"
        and unit["grant"] == j.grant
        and unit["epoch"] == j.epoch
        and gate.inbox.deps.valid(unit["readset"]),
        "beta_stale_unit",
    )
    require(gate.providers[unit["provider"]].external is False, "beta_synthetic_only")
    ev = j.events.get(receipt)
    require(
        ev and ev["kind"] in ("action.terminal", "action.reconciled"),
        "beta_action_receipt",
    )
    body = j.detail(receipt)
    act = next(
        (
            c["data"]
            for c in body["changes"]
            if c["collection"] == "action" and c["id"] == body["facts"].get("action")
        ),
        {},
    )
    require(
        act.get("request") == request
        and act.get("thread") == unit["thread"]
        and act.get("state") == "finished"
        and act.get("rc") == 0
        and not act.get("pending"),
        "beta_action_receipt",
    )
    t, w = Threads(j).get(unit["thread"])
    claim = w.data["material"].get("impression")
    require(
        w.ref == expected
        and t.version == unit["revision"]
        and claim
        and impression_stale(j, claim),
        "beta_stale_claim_required",
    )
    shown = image_impression_sources(j, unit)
    readings = {}
    for ref in (*claim["supports"], *claim["challenges"]):
        detail = j.detail(ref)
        tid = detail["facts"]["thread"]
        head = j.get("workset", tid, required=True)
        require(head.ref in shown and tid != t.data["id"], "beta_support_not_presented")
        prior = next(
            c["data"]["material"]
            for c in detail["changes"]
            if c["collection"] == "workset" and c["id"] == tid
        )
        current = source_text(head.data["material"])
        require(current, "beta_support_missing")
        row = readings.setdefault(head.ref, [head.version, current, []])
        if current != source_text(prior):
            row[2].append(ref)
    sources = tuple(
        Reading(ref, version, text, tuple(old))
        for ref, (version, text, old) in sorted(readings.items())
    )
    require(
        len(sources) >= 2 and any(s.corrects for s in sources),
        "beta_no_cross_history_change",
    )
    return unit, claim, sources


def consolidate(gate, request, expected, receipt, review):
    """Apply a reviewed statement only to the original signed workset."""
    from pisces_h01.codec import canonical, require
    from pisces_h01.continuity.threads import Threads, impression_stale

    j = gate.j
    with j._mutex:
        _, claim, sources = collect(gate, request, expected, receipt)
        before = canonical(claim)
    statement = review(sources)
    with j._mutex:
        unit, claim, checked = collect(gate, request, expected, receipt)
        require(sources == checked and before == canonical(claim), "beta_review_stale")
        require(
            type(statement) is str and statement != claim["statement"],
            "beta_no_revision",
        )
        corrected = tuple(s.ref for s in sources if s.corrects)
        after = {
            **claim,
            "statement": statement,
            "assessment": "revised",
            "challenges": list(dict.fromkeys([*claim["challenges"], *corrected])),
        }
        require(not impression_stale(j, after), "beta_review_incomplete")
        return Threads(j).revise(
            unit["thread"],
            unit["revision"],
            {"impression": after},
            unit=request,
            receipts=(receipt,),
            versions=unit["readset"],
            impression_refs=corrected,
        )


def archive_claims(j, grant, backend, binding, cue):
    from pisces_h01.codec import require
    from pisces_h01.continuity.recall import experiences
    from pisces_h01.continuity.threads import image_recall_current, impression_stale

    require(j._domain == "synthetic", "beta_synthetic_only")
    cursor = {"query": cue}
    claims = []
    for _ in range(4):
        rows, refs = experiences(j, grant, backend, binding, cursor)
        for row in rows["revisions"]:
            claim = row["material"].get("impression")
            if claim is not None and row["step"] in refs:
                current = image_recall_current(
                    j, row["step"], row["thread"], backend.domains
                )
                claims.append(
                    (row["step"], current and not impression_stale(j, claim), claim)
                )
        cursor = rows.get("next")
        if not cursor:
            break
    return claims
