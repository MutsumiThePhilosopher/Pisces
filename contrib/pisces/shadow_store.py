"""Apply committed receipts to an opt-in, durable shadow checkpoint."""

import json
import re
import sqlite3

from ledger import encode
from shadow_memory import ShadowMemory, SubjectResidual, checked_body, seal
from shadow_subject_store import SubjectBudgetStore

STORE_FORMAT = "pisces-shadow-store-cursor-v2"


def enrollment(raw):
    if not isinstance(raw, dict) or not raw:
        raise ValueError("shadow enrollment must map subjects to groups")
    if any(not isinstance(value, str) or not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,63}", value)
           for value in (*raw.keys(), *raw.values())):
        raise ValueError("invalid subject or group in shadow enrollment")
    return raw


class ShadowStore:
    def __init__(self, ledger, groups, *, subject_budget=False):
        self.ledger = ledger
        self.groups = enrollment(groups)
        db = ledger.db
        db.executescript("""
            CREATE TABLE IF NOT EXISTS shadow_checkpoint (
                singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                enrollment TEXT NOT NULL, cursor INTEGER NOT NULL, body TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS shadow_epochs (epoch INTEGER PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS shadow_applied (position INTEGER PRIMARY KEY, candidate TEXT NOT NULL UNIQUE);
        """)
        existing = db.execute("SELECT enrollment FROM shadow_checkpoint WHERE singleton=1").fetchone()
        manifest = encode(groups)
        if existing is not None and existing["enrollment"] != manifest:
            raise ValueError("shadow enrollment differs from the existing checkpoint")
        with db:
            if existing is None:
                start = db.execute("SELECT COALESCE(max(seq),0) FROM audit").fetchone()[0]
                seed = SubjectResidual(ShadowMemory(groups).checkpoint(), groups)
                db.execute("INSERT INTO shadow_checkpoint VALUES (1,?,?,?)", (manifest, start, encode(self.pack(seed.checkpoint(), start, 0))))
            db.execute("INSERT INTO shadow_epochs VALUES (?)", (ledger.epoch,))
        self.view = {}
        self.error = None
        self.subject_budget = SubjectBudgetStore(ledger, self.groups) if subject_budget else None

    @staticmethod
    def pack(model, cursor, updates):
        return seal({"format": STORE_FORMAT, "model": model, "cursor": cursor, "updates": updates})

    def load(self, saved):
        checkpoint = json.loads(saved["body"])
        body = checked_body(checkpoint)
        db = self.ledger.db
        latest = db.execute("SELECT COALESCE(max(position),0) FROM shadow_applied").fetchone()[0]
        if body["format"] == STORE_FORMAT:
            if body["cursor"] != saved["cursor"] or body["updates"] != latest:
                raise ValueError("shadow cursor or count differs from its checkpoint")
            memory = SubjectResidual.restore(body["model"], self.groups)
            if memory.used or memory.base.used:
                raise ValueError("unexpected receipt ids in bounded shadow checkpoint")
            return memory, latest, False

        memory = SubjectResidual.restore(checkpoint, self.groups)
        if latest or not memory.base.used <= memory.used:
            raise ValueError("invalid legacy shadow receipt index")
        ids = sorted(memory.used)
        db.executemany("INSERT INTO shadow_applied VALUES (?,?)", enumerate(ids, 1))
        memory.used.clear()
        memory.base.used.clear()
        return memory, len(ids), True

    def advance(self):
        # A failed shadow write leaves the factual receipt committed. Retry from the durable cursor.
        db = self.ledger.db
        try:
            with db:
                saved = db.execute("SELECT cursor,body FROM shadow_checkpoint WHERE singleton=1").fetchone()
                memory, updates, migrated = self.load(saved)
                cursor = saved["cursor"]
                rows = db.execute("""
                    SELECT audit.seq, audit.body, shadow_epochs.epoch AS enrolled_epoch
                    FROM audit LEFT JOIN shadow_epochs ON shadow_epochs.epoch=json_extract(audit.body,'$.epoch')
                    WHERE audit.seq>? AND kind='receipt' AND json_extract(audit.body,'$.action')='check'
                    ORDER BY audit.seq
                """, (cursor,))
                for row in rows:
                    receipt = json.loads(row["body"])
                    if row["enrolled_epoch"] is not None and receipt["status"] == "applied" and receipt["subject"] in self.groups:
                        candidate = receipt["candidate"]
                        added = db.execute("INSERT INTO shadow_applied VALUES (?,?) ON CONFLICT(candidate) DO NOTHING",
                                           (updates + 1, candidate))
                        if added.rowcount:
                            memory.update(self.ledger, candidate)
                            memory.used.clear()
                            updates += 1
                    cursor = row["seq"]
                model = memory.checkpoint()
                if migrated or cursor != saved["cursor"]:
                    checkpoint = self.pack(model, cursor, updates)
                    db.execute("UPDATE shadow_checkpoint SET cursor=?,body=? WHERE singleton=1", (cursor, encode(checkpoint)))
            self.view = {"updates": updates, "cursor": cursor, "sha256": seal({"model": model, "updates": updates})["sha256"],
                         "p_found": {subject: memory.probability(subject) for subject in self.groups}}
            self.error = None
        except (sqlite3.Error, ValueError, KeyError, TypeError, AttributeError) as error:
            self.error = str(error)
        if self.subject_budget is not None and self.error is None:
            self.subject_budget.advance()

    def status(self):
        status = {**self.view, "last_error": self.error}
        if self.subject_budget is not None:
            status["subject_budget"] = self.subject_budget.status()
        return status
