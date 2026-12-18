"""Problems are conclusions with provenance. They convey no grants or instructions."""
from __future__ import annotations

from .codec import canonical, key
from .events import effect
from .store import stage

SCHEMA = """
CREATE TABLE IF NOT EXISTS issues (
  id TEXT PRIMARY KEY, kind TEXT, subject TEXT, refs TEXT, status TEXT, detail TEXT,
  created INTEGER, changed INTEGER, cause TEXT, revision TEXT,
  last_attempt INTEGER, next_eligible INTEGER, attempts INTEGER, access_scope TEXT);
CREATE INDEX IF NOT EXISTS active_issues ON issues(status,changed);
"""


def change(db, event, kind, subject, refs, detail, *, opened=True, access="identity"):
    iid = key("issue", kind, subject)
    before = db.execute("SELECT * FROM issues WHERE id=?", (iid,)).fetchone()
    status = "open" if opened else "closed"
    if not opened and (not before or before["status"] == "closed"):
        return
    if before and before["detail"] == canonical(detail) and before["status"] == status:
        return
    now = event["observed_at"]
    links = list(dict.fromkeys(refs))
    spec = effect(event, "issue.changed", {"issue": iid, "kind": kind, "subject": subject,
                                         "status": status, "refs": links, "detail": detail}, links)
    stage(db, spec)
    db.execute("""
        INSERT INTO issues VALUES (?,?,?,?,?,?,?,?,?,?,NULL,0,0,?)
        ON CONFLICT(id) DO UPDATE SET refs=excluded.refs,status=excluded.status,
            detail=excluded.detail,changed=excluded.changed,cause=excluded.cause,
            revision=excluded.revision,next_eligible=0""",
               (iid, kind, subject, canonical(links), status, canonical(detail), now, now,
                event["event_id"], spec["eid"], access))
