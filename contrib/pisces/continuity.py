"""Account for discontinuities at controller startup without inferring unseen events."""

import json


def inventory(db):
    # Unsigned proposals cannot be retried after an epoch change. Signed work
    # belongs to the file gateway, even if no receipt has yet been consumed.
    unsigned = db.execute("""
        SELECT count(*) FROM candidates c LEFT JOIN receipts r ON c.id=r.id
        LEFT JOIN file_signouts f ON c.id=f.candidate
        WHERE r.id IS NULL AND f.candidate IS NULL
          AND json_extract(c.body,'$.action') IN ('check','continue')
    """).fetchone()[0]
    open_files = dict(db.execute("""
        SELECT status,count(*) FROM file_signouts WHERE status!='consumed' GROUP BY status
    """))
    return dict(unsigned=unsigned, open_files=open_files)


def resume(ledger, gateway, now):
    """Run before accepting input. Bounds describe journal coverage, not downtime."""
    db = ledger.db
    previous = db.execute("SELECT body,seq FROM audit WHERE kind='controller_resume' ORDER BY seq DESC LIMIT 1").fetchone()
    interrupted, last_attempt = db.execute("""
        SELECT count(*), max(json_extract(body,'$.at')) FROM audit
        WHERE kind='recovery_started' AND seq>?
    """, (previous[1] if previous else 0,)).fetchone()
    gap = None
    if ledger.epoch > 1:
        gap = dict(coverage="unknown", last_record=None, resumed_at=now, clock_reversed=None)
        if previous:
            marker = json.loads(previous[0])
            # An incomplete recovery is not a fresh observation boundary.
            if marker["epoch"] + interrupted == ledger.epoch - 1:
                last = db.execute("""
                    SELECT json_extract(body,'$.at') FROM receipts
                    WHERE json_extract(body,'$.epoch')=? ORDER BY rowid DESC LIMIT 1
                """, (marker["epoch"],)).fetchone()
                start = last[0] if last else marker["at"]
                gap.update(last_record=start, clock_reversed=now < start)
    if gap is not None and last_attempt is not None and now < last_attempt:
        gap["clock_reversed"] = True
    before = inventory(db)
    if gateway is not None and before["open_files"]:
        with db:
            ledger.audit("recovery_started", epoch=ledger.epoch, at=now, before=before)
        # Existing witnesses may still establish a prior effect on a reversed clock.
        gateway.recover(now, retry=not (gap and gap["clock_reversed"]))
    report = dict(epoch=ledger.epoch, at=now, gap=gap, before=before, after=inventory(db))
    if interrupted:
        report["interrupted_recoveries"] = interrupted
    with db:
        ledger.audit("controller_resume", **report)
    return report
