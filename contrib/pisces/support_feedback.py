"""Persist observed schedule consequences outside the isolated proposal worker."""

import sqlite3

from support import valid_delta, verified_move


class Feedback:
    def __init__(self, path):
        self.db = sqlite3.connect(path)
        self.db.execute("""
            CREATE TABLE IF NOT EXISTS moves(
                subject TEXT, source TEXT, destination TEXT, item TEXT,
                revision INTEGER, delta INTEGER,
                UNIQUE(subject, item, revision))
        """)

        self.db.execute("""
            CREATE TABLE IF NOT EXISTS disputed_moves(
                subject TEXT, source TEXT, destination TEXT, item TEXT,
                revision INTEGER, delta INTEGER,
                UNIQUE(subject, item, revision, source, destination, delta))
        """)

    def observe(self, proposal, reply):
        """Called by the workbench on its verify channel, never on apply."""
        if not verified_move(proposal, reply) or not valid_delta(reply.get("goal_delta")):
            return False
        revision, delta = reply["revision"], reply["goal_delta"]
        values = (proposal["subject"], proposal["from_slot"], proposal["to_slot"],
                  proposal["item"], revision, delta)
        with self.db:
            inserted = self.db.execute("INSERT OR IGNORE INTO moves VALUES (?,?,?,?,?,?)", values)
            if not inserted.rowcount:
                # Keep contradictory evidence across restarts. Exact repeats
                # cannot create or resolve a dispute.
                self.db.execute("""
                    INSERT OR IGNORE INTO disputed_moves
                    SELECT ?,?,?,?,?,? WHERE NOT EXISTS (
                        SELECT 1 FROM moves WHERE subject=? AND source=? AND destination=?
                        AND item=? AND revision=? AND delta=?)
                """, values + values)
        return inserted.rowcount == 1

    def history(self, packet, limit=2):
        rows = self.db.execute("""
            SELECT delta FROM moves WHERE subject=? AND source=? AND destination=?
            AND NOT EXISTS (
                SELECT 1 FROM disputed_moves d WHERE d.subject=moves.subject
                AND d.item=moves.item AND d.revision=moves.revision)
            ORDER BY rowid DESC LIMIT ?
        """, (packet["subject"], packet["protected_slot"], packet["target_slot"], limit))
        return [dict(subject=packet["subject"], verified=True, kind="observed_move", goal_delta=value)
                for value, in reversed(rows.fetchall())]
