"""Reconstruct first-person workbench episodes from committed proposals and receipts."""

import json

import acquisition
import journal

from attention import EPISODE_MODES
from prediction import MISSING


def episodes(ledger, *, current_only=False):
    """Scope live recall before truncation, leaving the history view intact."""
    source = "file_confirmation" if ledger.file_confirmations is not None else "simulation"
    rows = ledger.db.execute("""
        SELECT c.body, r.body FROM receipts r JOIN candidates c USING(id)
        WHERE json_extract(c.body,'$.action') IN ('check','continue')
          AND (?=0 OR json_extract(c.body,'$.action')!='check' OR
               CASE WHEN json_extract(r.body,'$.status')='rejected'
                    THEN coalesce(json_extract(c.body,'$.check_source'),'simulation')
                    ELSE coalesce(json_extract(r.body,'$.evidence.source'),'simulation')
               END=?)
        ORDER BY r.rowid DESC LIMIT 64
    """, (current_only, source))
    for proposed, settled in rows:
        c, r = json.loads(proposed), json.loads(settled)
        if c["id"] != r["candidate"] or c["subject"] != r["subject"] or c["action"] != r["action"]:
            continue
        if r["status"] not in ("applied", "rejected"):
            continue
        yield dict(id=c["id"], epoch=c["epoch"], settled_at=r["at"], subject=c["subject"],
                   expectation=c["expectation"], condition=c["condition"], action=c["action"],
                   reason=c["decision"]["reason"], predicted=c["prediction"]["external"],
                   status=r["status"], observed=r.get("observed"), rejection=r.get("reason"),
                   matched=r.get("external_match"),
                   rest_prediction=c["alternatives"].get("rest", {}).get("external"))


def report_after_check(ledger, candidate, expectation, subject, now):
    """Receipt order establishes when we learned the report, independent of its timestamp."""
    check = acquisition.own_check(ledger, subject, expectation, now)
    if check and check["ref"] == candidate:
        report = acquisition.first_report(ledger, subject, expectation, now, after=check["seq"])
        if report:
            return report["ref"], report["source_at"], report["learned_at"], report["epoch"]


def reconsider(ledger, past, now):
    """Link a miss to a later visible confirmation without rewriting the receipt."""
    reviewed = ledger.recent_reviews()
    groups = {}
    for episode in past:
        if (episode["action"] != "check" or episode["status"] != "applied"
                or episode["observed"] != MISSING):
            continue
        subject = episode["subject"]
        confirmation = report_after_check(ledger, episode["id"], episode["expectation"], subject, now)
        if confirmation:
            groups.setdefault(subject, []).append((episode, confirmation))
    for subject, group in groups.items():
        note = journal.visible(ledger.facts(subject).get("note"), now)
        note_id = note["id"] if note else None
        for anchor, confirmation in group:
            key = [anchor["id"], confirmation[0], note_id]
            if tuple(key) in reviewed:
                continue
            delta = confirmation[1] - anchor["settled_at"]
            ordering = "before_check" if delta < 0 else "after_check" if delta > 0 else "same_second"
            return dict(report_time=ordering, refs=[anchor["id"]], status=anchor["status"],
                        learned_at=confirmation[2], learned_epoch=confirmation[3], prediction_matched=anchor["matched"],
                        hypothetical_rest=anchor["rest_prediction"], changed_outcome=None,
                        review=key, observed_at_check=anchor["observed"], confirmed_at=confirmation[1],
                        checked_at=anchor["settled_at"], note_refs=[note_id] if note_id else [],
                        later_confirmations=len(group))
    return None


def recall(ledger, snapshot, now):
    if (snapshot["condition"] != "no_appointment" or snapshot["trigger"] not in ("startup", "timer")
            or "workspace" in snapshot):
        return None
    if (ledger.resource(now) or {}).get("cpu_busy_pct", 0) >= 80:
        return None
    used = {key for row in ledger.db.execute("""
        SELECT json_extract(c.body,'$.recollection.refs') FROM receipts r JOIN candidates c USING(id)
        WHERE json_extract(r.body,'$.status')='applied' AND json_extract(c.body,'$.recollection') IS NOT NULL
        ORDER BY r.rowid DESC LIMIT 64
    """) for key in json.loads(row[0])}
    past = [e for e in episodes(ledger, current_only=True) if e["settled_at"] <= now]
    review = reconsider(ledger, past, now)
    if review:
        return review
    if snapshot["notes"] and ledger.attention != "paced-memory":
        return None
    follow = follow_memory(ledger, now)
    if follow:
        return follow
    available = [e for e in past if e["id"] not in used]
    if not available:
        return None
    anchor = max(available, key=lambda e: (e["matched"] is False, e["status"] == "rejected"))
    partners = available if ledger.attention in EPISODE_MODES else past
    linked = next((e for e in partners if e["subject"] == anchor["subject"]
                   and e["action"] == anchor["action"] and e["expectation"] != anchor["expectation"]), None)
    result = dict(refs=[anchor["id"]], status=anchor["status"], prediction_matched=anchor["matched"],
                  hypothetical_rest=anchor["rest_prediction"], changed_outcome=None)
    if linked:
        result["refs"].append(linked["id"])
        if anchor["status"] == linked["status"] == "applied":
            result["changed_outcome"] = anchor["observed"] != linked["observed"]
    return result


def follow_episodes(ledger, now):
    """Reconstruct the review and the first later report from separate audit entries."""
    if not ledger.follow_review:
        return []
    from concern import from_ledger
    visible = [s["key"] for s in from_ledger(ledger.db, now)["states"]
               if s["status"] in ("insufficient", "waiting", "overdue", "already_contacted")]
    if not visible:
        return []
    rows = ledger.db.execute("""
        SELECT r.id, r.actor, r.topic, r.anchor, r.expected, r.reviewed,
               json_extract(a.body,'$.trigger'), json_extract(a.body,'$.epoch'),
               e.id, json_extract(e.body,'$.at')
        FROM audit a JOIN local_reviews r ON r.id=json_extract(a.body,'$.local_id')
        LEFT JOIN events e ON e.seq=(
            SELECT n.seq FROM events n JOIN audit b ON n.id=json_extract(b.body,'$.id')
            WHERE b.kind='event' AND b.seq>a.seq AND n.disposition='applied'
              AND json_extract(n.body,'$.kind')='follow_arrival'
              AND json_extract(n.body,'$.subject')=r.actor
              AND json_extract(n.body,'$.value.topic')=r.topic
              AND json_extract(n.body,'$.at')>r.anchor AND json_extract(n.body,'$.at')<=?
            ORDER BY b.seq LIMIT 1)
        WHERE a.kind='follow_review' AND r.reviewed<=?
          AND r.reviewed=json_extract(a.body,'$.at') AND r.anchor=json_extract(a.body,'$.anchor')
          AND (r.actor, r.topic) IN (
              SELECT json_extract(value,'$[0]'), json_extract(value,'$[1]') FROM json_each(?))
        ORDER BY a.seq DESC LIMIT 32
    """, (now, now, json.dumps(visible)))
    result = []
    for key, actor, topic, anchor, expected, reviewed, trigger, epoch, event, arrival in rows:
        ordering = None
        if arrival is not None:
            ordering = ("before_review" if arrival < reviewed else
                        "same_second" if arrival == reviewed else "after_review")
        result.append(dict(id=f"follow:{key}", epoch=epoch, subject=actor, topic=topic,
                           action="local_review", trigger=trigger, anchor=anchor, expected=expected,
                           reviewed_at=reviewed, at_review="no_new_report", report=event,
                           arrival_at=arrival, ordering=ordering))
    return result


def follow_memory(ledger, now):
    if not ledger.follow_review:
        return None
    used = {row[0] for row in ledger.db.execute("""
        SELECT json_extract(c.body,'$.recollection.follow.id')
        FROM candidates c JOIN receipts r USING(id)
        WHERE json_extract(r.body,'$.status')='applied'
          AND json_extract(c.body,'$.recollection.follow.id') IS NOT NULL
    """)}
    for episode in follow_episodes(ledger, now):
        if episode["report"] and episode["id"] not in used:
            return dict(refs=[episode["id"]], follow=episode)
    return None
