"""Bounded join of work citations with the existing H01 projection.

Never select a file to probe here. This adapter runs after the ordinary H01
boundary, and only handles evidence belonging to the active work.
"""
from dataclasses import dataclass
import json

from .. import experience
from ..codec import Rejected, canonical, require
from .cwm_scope import OBSERVER, REPORT, current_epoch, segment


@dataclass(frozen=True)
class Sources:
    basis: object
    samples: tuple
    reports: tuple
    forecasts: tuple

    def permits(self, observation):
        o = observation
        if o["domain"] != "private" or o["threads"] != [self.basis.thread]:
            return False
        if o["source"] == OBSERVER:
            return any(o["segment"] == segment(self.basis.thread, obj)
                       and set(o["refs"]) <= {ref for _, ref in samples}
                       for obj, samples in self.samples)
        return (o["source"] == REPORT and bool(self.reports)
                and o["segment"] == segment(self.basis.thread, REPORT)
                and o["refs"] == [ref for ref, _ in self.reports])


def collect(r, basis):
    """Only signed native receipts cited in this workset, or their direct samples."""
    require(not experience.quarantined(r.db), "identity_quarantined")
    root = r.control.root
    samples, forecasts, reports, entries = {}, [], [], []
    for ref in basis.refs:
        event = r.db.execute(
            "SELECT kind, producer, refs, occurred FROM events WHERE id=? AND branch=? AND mode='actual'",
            (ref, root)).fetchone()
        if not event:
            continue
        kind = event["kind"]
        if kind == "evidence.changed" and event["producer"] == "operator" and len(reports) < 4:
            # The current carrier has four slots. A withdrawn report remains
            # in native history and must not displace a current report.
            if r.db.execute("""SELECT 1 FROM evidence WHERE id=? AND active AND owner='operator'
                    AND access_scope='identity' AND class IN ('external_report','document_claim')""",
                    (ref,)).fetchone() and set(json.loads(event["refs"])) <= {root, *basis.refs}:
                reports.append((ref, event["occurred"]))
            continue
        if kind == "prediction.registered" and event["producer"] == "model":
            row = r.db.execute("""SELECT p.*, d.status, d.last_ref, o.evidence, o.reason, o.actual
                FROM predictions p JOIN decisions d ON p.id=d.prediction
                LEFT JOIN outcomes o ON o.id=d.last_ref AND p.id=o.prediction AND d.status=o.status
                WHERE p.id=? AND p.branch=? AND p.matcher='file/v1' AND p.conditions='[]' AND p.basis='[]'""",
                (ref, root)).fetchone()
            if not row:
                continue
            if row["status"] == "pending":
                forecasts.append(dict(row))
                continue
            if (row["status"] not in ("verified", "contradicted") or row["reason"] != "observed"
                    or len(evidence := json.loads(row["evidence"])) != 1):
                continue
            sample, resolution, parent = evidence[0], row["last_ref"], ref
        elif kind == "observation.recorded" and event["producer"] == "observer":
            sample, resolution, parent = ref, None, root
        else:
            continue
        found = r.db.execute("""SELECT o.object, o.detail, o.seq FROM observations o
            JOIN events e ON e.id=o.id AND e.producer='observer' AND e.refs=?
            WHERE o.id=? AND o.branch=? AND o.matcher='file/v1' AND o.covered=1""",
            (canonical([parent]), sample, root)).fetchone()
        if found:
            entries.append((ref, sample, resolution))
            detail = json.loads(found["detail"])
            if not detail.get("exists") or detail.get("field") in ("version", "rule"):
                samples.setdefault(found["object"], []).append((found["seq"], detail.get("field"), sample))
    ordered = tuple((obj, tuple((field, ref) for _, field, ref in sorted(group)))
                    for obj, group in samples.items())
    return Sources(basis, ordered, tuple(reports), tuple(forecasts)), entries


def prepare(r, owner, basis):
    """Called inside ordinary synchronized maintenance, never during replay."""
    from .cwm_experience import adopt
    from .cwm_observer_producer import SourceMapping, select_maintenance_refs
    try:
        require(owner.basis(basis.thread) == basis, "cwm_work_advanced")
        sources, entries = collect(r, basis)
    except Rejected:
        owner.g.controls.check_projection()
        return None
    adopt(r, owner, basis, entries)
    notices = []
    for obj, captured in sources.samples[:3]:
        stream = segment(basis.thread, obj)
        mapping = SourceMapping(OBSERVER, stream, obj, "private", basis.thread, "cwm." + stream)
        refs = select_maintenance_refs(r, mapping, captured)
        if refs:
            notices.append((mapping, refs))
    return sources, notices


async def publish(owner, plan):
    """Publish after the native session closes. Ordinary Inbox owns all writes."""
    if not plan:
        return
    from .cwm_observer_producer import publish_current
    from .inbox import Observation
    sources, notices = plan
    g, basis = owner.g, sources.basis
    for mapping, refs in notices:
        await publish_current(g, mapping, refs)
    if not sources.reports:
        return
    try:
        require(owner.basis(basis.thread) == basis, "cwm_work_advanced")
    except Rejected:
        g.controls.check_projection()
        return
    stream = segment(basis.thread, REPORT)
    refs = tuple(ref for ref, _ in sources.reports)
    text = canonical(dict(kind="attributed_reports", count=len(refs), truth_verified=False))
    notice = Observation(REPORT, stream, 1, max(at for _, at in sources.reports), text, "private",
                         effects=("cwm." + stream,), threads=(basis.thread,), refs=refs)
    head = g.j.get("stream", notice.stream)
    if head:
        from dataclasses import replace
        prior = g.j.get("inbox", head.data["id"], required=True)
        old = prior.data["observation"]
        if (old["phase"] not in ("final", "edited")
                or current_epoch(g.j, prior) and old["refs"] == list(refs)):
            return
        notice = replace(notice, phase="edited", revision=head.data["revision"] + 1)
    await g.inbox.receive(notice)
