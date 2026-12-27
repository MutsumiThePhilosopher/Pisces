"""Consume a selected Care card through the existing idle activation."""
from .care_candidate import KIND, active
from .cognition_motivation import Proposal
from .impression_care import wake_available, wake_key

REASON = "review_elected_care"


def enabled(gate):
    if active(gate) and gate.care_review_epoch:
        return True
    if gate.j._domain != "private":
        return False
    from .personal_runtime import ApprovedLabels
    labels = getattr(gate, "personal_archive_labels", None)
    return type(labels) is ApprovedLabels and labels.available(gate)


def _basis(board, ident, row):
    """Return the evidence coordinate shared across renewed resume authority."""
    if not row or row.data["content"]["kind"] != KIND:
        return None
    item = row.data["content"]
    body = item["data"]
    private_alias = board.j._domain == "private" and "opportunity" in body
    if not private_alias and body.get("carried", {}).get("basis") not in (
            "historical_covered_discrepancy", "migrated_current_gap"):
        return None
    if not board.alive(row, ident):
        return None
    refs = tuple(ref for ref in item["refs"] if ref != body["authority_ref"])
    return item["target"], wake_key(item["target"], refs)


def offer(board, ident, row, allowed):
    """This is a consumer of H03 order, never a second nomination."""
    g, j = board.g, board.j
    if (not enabled(g) or not g.cfg.broadcast
            or g.active or g.admitting or g.queue or g.draining or g.ledger.pending()
            or g.ledger.remaining() <= 1 or not g.controls.room("monolith")):
        return None
    basis = _basis(board, ident, row)
    if not basis:
        return None
    thread, attempt = basis
    t, w = j.get("thread", thread), j.get("workset", thread)
    if (not t or not w or t.data["state"] != "dormant" or t.data["waiting"]
            or t.data["goal"] or t.data["next_action"] or w.data["material"].keys() - {"note"}
            or t.data.get("eligible_at") and t.data["eligible_at"] > j.clock()
            or not set(t.domains + w.domains + row.domains) <= allowed
            or j.get("followup", thread) or j.get("migration", thread)
            or not wake_available(j, attempt) or any(g.inbox.relevant(thread))
            or any(a.data["thread"] == thread and
                   a.data["state"] not in ("finished", "rejected", "cancelled", "failed")
                   for a in j.items("action").values())):
        return None
    from .cognition_compute import prelaunch_possible
    if not prelaunch_possible(g, thread):
        return None
    return t, Proposal("wander", j._domain, thread, attempt, (w.ref, row.ref), cost=1,
                       reason=REASON)


def before_service_retry(gate, cursor, proposal, marker):
    """Build the single-use update after native recovery proves no work began."""
    j = gate.j
    candidate = marker.get("care_wake")
    if not candidate or not enabled(gate):
        return None
    claim = j.get("access", proposal["id"])
    if (not claim or claim.ref != cursor.ref or claim.data.get("retry_used")
            or claim.data.get("retry_ready")
            or claim.data.get("thread") != proposal["thread"]
            or claim.data.get("ref") != candidate[1]
            or j.events[cursor.ref]["seq"] != marker.get("through")):
        return None
    return proposal["id"], claim, dict(claim.data, retry_ready=True)


def current(board, cursor, proposal, marker, allowed):
    """Only the still-selected publication can support a Care wake request."""
    j = board.j
    ident, coordinate = marker["care_wake"]
    selected = j.get("cursor", "board")
    if not selected or ident not in selected.data["selected"]:
        return False
    row = j.get("workspace", ident)
    if not row or row.ref != coordinate or not set(row.domains) <= set(allowed):
        return False
    if _basis(board, ident, row) != (proposal["thread"], proposal["id"]):
        return False
    t, w = j.get("thread", proposal["thread"]), j.get("workset", proposal["thread"])
    access = j.get("access", proposal["id"])
    return bool(cursor and t and w and t.ref == cursor.ref and t.data["state"] == "runnable"
                and access and access.ref == cursor.ref
                and cursor.data.get("active") == proposal and cursor.data.get("activation") == marker
                and (j.grant, j.epoch) == (marker["grant"], marker["epoch"])
                and [w.ref, row.ref] == list(proposal["refs"]))
