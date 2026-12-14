"""Explain the source of a current confirmation from the local evidence trail."""

import json
import re

from prediction import FOUND, MISSING


def first_report(ledger, subject, expectation, now, *, after=0):
    """Use the earliest matching journal position, even for a backdated report."""
    row = ledger.db.execute("""
        SELECT b.seq, e.body, b.body FROM events target
        JOIN events e ON e.seq>target.seq AND json_extract(e.body,'$.subject')=?
        JOIN audit b ON b.kind='event' AND json_extract(b.body,'$.id')=json_extract(e.body,'$.id')
        WHERE target.id=? AND target.disposition='applied'
          AND json_extract(target.body,'$.subject')=? AND json_extract(target.body,'$.kind')='expectation'
          AND json_extract(target.body,'$.at')<=?
          AND e.disposition='applied' AND json_extract(e.body,'$.kind')='confirmation'
          AND json_extract(e.body,'$.value.expected_version')=json_extract(target.body,'$.version')
          AND json_extract(e.body,'$.at')<=? AND b.seq>?
          AND coalesce(json_extract(b.body,'$.received_at'),0)<=?
          AND json_extract(b.body,'$.kind')='confirmation'
          AND json_extract(b.body,'$.source')=json_extract(e.body,'$.source')
          AND json_extract(b.body,'$.at')=json_extract(e.body,'$.at')
          AND json_extract(b.body,'$.version')=json_extract(e.body,'$.version')
          AND json_extract(b.body,'$.subject')=? AND json_extract(b.body,'$.value')=json_extract(e.body,'$.value')
        ORDER BY b.seq LIMIT 1
    """, (subject, expectation, subject, now, now, after, now, subject)).fetchone()
    if row:
        seq, raw, marker = row
        event, audit = json.loads(raw), json.loads(marker)
        return dict(seq=seq, kind="report", ref=event["id"], source=event["source"],
                    source_at=event["at"], learned_at=audit.get("received_at"), epoch=audit.get("received_epoch"))


def own_check(ledger, subject, expectation, now):
    """A choice, a private lookup and a rejected receipt do not establish an observation."""
    row = ledger.db.execute("""
        SELECT a.seq, c.body, r.body FROM effects e
        JOIN candidates c ON c.id=e.candidate JOIN receipts r ON r.id=c.id
        JOIN audit a ON a.kind='receipt' AND json_extract(a.body,'$.candidate')=json_extract(r.body,'$.candidate')
                    AND a.body=r.body
        WHERE e.subject=? AND e.expectation=? AND e.action='check'
          AND json_extract(c.body,'$.id')=c.id AND json_extract(r.body,'$.candidate')=c.id
          AND json_extract(c.body,'$.action')='check' AND json_extract(r.body,'$.action')='check'
          AND json_extract(c.body,'$.subject')=? AND json_extract(r.body,'$.subject')=?
          AND json_extract(c.body,'$.expectation')=?
          AND json_extract(r.body,'$.status')='applied'
          AND json_extract(r.body,'$.observed')=e.observed AND e.observed IN (?,?)
          AND json_extract(r.body,'$.at')<=?
        ORDER BY a.seq LIMIT 1
    """, (subject, expectation, subject, subject, expectation, FOUND, MISSING, now)).fetchone()
    if row:
        seq, proposed, receipt = row
        c, r = json.loads(proposed), json.loads(receipt)
        channel = r.get("evidence", {}).get("source", "simulation")
        if channel != c.get("check_source", "simulation"):
            return None
        return dict(seq=seq, kind="check", ref=r["candidate"], source=channel,
                    learned_at=r["at"], epoch=r["epoch"], predicted=c["prediction"]["external"],
                    observed=r["observed"])


def explain(ledger, subject, now):
    if type(subject) is not str or not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", subject):
        raise ValueError("invalid subject")
    result = dict(subject=subject, expectation=None, status="unknown", first_basis=None,
                  first_learned_at=None, observations=[])
    row = ledger.db.execute("""
        SELECT body FROM facts JOIN events USING(seq)
        WHERE subject=? AND stream='expectation'
    """, (subject,)).fetchone()
    if not row:
        return result
    target = json.loads(row[0])
    if target["at"] > now:
        return result
    key, version = target["id"], target["version"]
    result["expectation"] = dict(id=key, version=version)
    report = first_report(ledger, subject, key, now)
    check = own_check(ledger, subject, key, now)
    steps = sorted((item for item in (report, check) if item), key=lambda item: item["seq"])
    result["observations"] = steps
    for step in steps:
        if step["kind"] == "report" or step.get("observed") == FOUND:
            result.update(status="confirmed", first_basis=step["kind"], first_learned_at=step["learned_at"])
            break
    return result
