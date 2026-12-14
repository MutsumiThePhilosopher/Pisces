"""Persistent one-question budget for local, fictional preference interviews."""

import secrets
import sqlite3

from preference import ASK_COST, EXPECTED_REPLY, FIELD, SLOTS, alternatives


def valid_person(person):
    # SQLite TEXT affinity otherwise aliases integer 1 and string "1".
    return type(person) is str and bool(person)


def valid_time(now):
    return type(now) is int and 0 <= now <= 2**63 - 1 - 60


class Interviews:
    """Single coordinator and single writer. No transport or real user data."""

    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA secure_delete=ON")
        self.db.execute("""CREATE TABLE IF NOT EXISTS participants(
            person TEXT PRIMARY KEY, revision INTEGER NOT NULL, state TEXT NOT NULL,
            slot TEXT, ticket TEXT UNIQUE, expires INTEGER)""")

        self.db.execute("""CREATE TABLE IF NOT EXISTS deferred_uses(
            person TEXT, revision INTEGER, request TEXT, at INTEGER,
            PRIMARY KEY(person, revision, request))""")
        self.db.execute("""CREATE TRIGGER IF NOT EXISTS clear_deferred AFTER UPDATE ON participants
            WHEN NEW.state!='permit' OR OLD.revision!=NEW.revision
            BEGIN DELETE FROM deferred_uses WHERE person=OLD.person; END""")

    def defer(self, person, revision, request, now):
        """Record a trusted local scheduling deferral against the current permit."""
        if not valid_person(person):
            return False
        if (type(revision) is not int or type(request) is not str or not 1 <= len(request) <= 96
                or not valid_time(now)):
            raise ValueError("invalid deferral")
        with self.db:
            row = self.db.execute("""INSERT OR IGNORE INTO deferred_uses
                SELECT person, revision, ?, ? FROM participants
                WHERE person=? AND revision=? AND state='permit' AND ticket IS NULL""",
                (request, now, person, revision))
            return row.rowcount == 1

    def propose_from_history(self, now, *, recent=False):
        """Estimate one minute of future demand from past unresolved uses only."""
        window = 60 if recent else 180
        return self._rank(None, now, "value", window=window)

    def update(self, person, revision, kind, *, author, verified, slot=None):
        if (verified is not True or not valid_person(person) or not valid_person(author)
                or author != person or type(revision) is not int
                or revision < 1 or kind not in ("permit", "declare", "withdraw", "decline")
                or (slot not in SLOTS if kind == "declare" else slot is not None)):
            return False
        with self.db:
            # A tie cannot establish which declaration is newer. Preserve
            # the revision but clear both the answer and any open ticket.
            if kind == "declare":
                conflict = self.db.execute("""UPDATE participants
                    SET state='disputed', slot=NULL, ticket=NULL, expires=NULL
                    WHERE person=? AND revision=? AND state='declare' AND slot!=?""",
                    (person, revision, slot))
                if conflict.rowcount:
                    return True
            cursor = self.db.execute("""INSERT INTO participants VALUES (?,?,?, ?,NULL,NULL)
                ON CONFLICT(person) DO UPDATE SET revision=excluded.revision, state=excluded.state,
                slot=excluded.slot, ticket=NULL, expires=NULL
                WHERE excluded.revision > participants.revision
                   OR (excluded.revision=participants.revision
                       AND excluded.state IN ('withdraw','decline')
                       AND participants.state NOT IN ('withdraw','decline'))""",
                (person, revision, kind, slot))
            return cursor.rowcount == 1

    def suggestion(self, person):
        if not valid_person(person):
            return "hold"
        row = self.db.execute("SELECT slot FROM participants WHERE person=? AND state='declare'",
                              (person,)).fetchone()
        return row["slot"] if row else "hold"

    def propose(self, opportunities, now, *, strategy="value"):
        """Rank possible questions by future uses of a single preference answer."""
        if strategy not in ("value", "first", "never"):
            raise ValueError("unknown strategy")
        if strategy == "never":
            return None
        if any(type(count) is not int or count < 0 for count in opportunities.values()):
            raise ValueError("expected nonnegative use counts")
        return self._rank(opportunities, now, strategy)

    def _rank(self, opportunities, now, strategy, *, window=None):
        if not valid_time(now):
            raise ValueError("invalid time")
        with self.db:
            self.db.execute("""UPDATE participants SET state='unanswered', ticket=NULL, expires=NULL
                               WHERE ticket IS NOT NULL AND expires<=?""", (now,))
            if self.db.execute("SELECT 1 FROM participants WHERE ticket IS NOT NULL").fetchone():
                return None
            if window is not None:
                rows = self.db.execute("""SELECT d.person, count(*) FROM deferred_uses d
                    JOIN participants p USING(person,revision)
                    WHERE p.state='permit' AND d.at>? AND d.at<=?
                    GROUP BY d.person ORDER BY d.person""", (now-window, now))
                opportunities = {p: n*60/window for p,n in rows}
            permitted = {r["person"]: r["revision"] for r in self.db.execute(
                "SELECT person,revision FROM participants WHERE state='permit'")}
            gains = {p: n * EXPECTED_REPLY * min(alternatives(.5).values()) - ASK_COST
                     for p, n in opportunities.items() if p in permitted and n}
            if not gains:
                return None
            person = max(gains, key=gains.get) if strategy == "value" else next(iter(gains))
            if gains[person] <= 0:
                return None
            ticket = secrets.token_hex(16)
            self.db.execute("UPDATE participants SET ticket=?,expires=? WHERE person=?",
                            (ticket, now+60, person))
            return dict(person=person, field=FIELD, revision=permitted[person], ticket=ticket)

    def receive(self, issue, now, *, author, verified, status, slot=None):
        if (not isinstance(issue, dict) or not valid_time(now) or not valid_person(author)
                or not valid_person(issue.get("person")) or type(issue.get("ticket")) is not str
                or verified is not True or issue.get("field") != FIELD or issue.get("person") != author
                or type(issue.get("revision")) is not int or status not in ("answered", "declined", "revoked")
                or (slot not in SLOTS if status == "answered" else slot is not None)):
            return False
        state = {"answered": "declare", "declined": "decline", "revoked": "withdraw"}[status]
        with self.db:
            # Persist expiry for this exact question before a clock rollback can reopen it.
            expired = self.db.execute("""UPDATE participants SET state='unanswered',ticket=NULL,expires=NULL
                WHERE person=? AND state='permit' AND revision=? AND ticket=? AND expires<=?""",
                (author, issue["revision"], issue["ticket"], now))
            if expired.rowcount:
                return False
            cursor = self.db.execute("""UPDATE participants SET state=?, slot=?,ticket=NULL,expires=NULL
                WHERE person=? AND state='permit' AND revision=? AND ticket=? AND expires>? AND expires<=?""",
                (state, slot, author, issue["revision"], issue.get("ticket"), now, now+60))
            return cursor.rowcount == 1
