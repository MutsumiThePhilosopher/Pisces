"""Maintain an opt-in subject-budget shadow from the committed receipt index."""

import json
import sqlite3

from ledger import encode
from shadow_memory import checked_body, probability, seal, update_subject_score, verified_observation

FORMAT = "pisces-shadow-subject-budget-v1"


class SubjectBudgetStore:
    def __init__(self, ledger, groups):
        self.ledger = ledger
        self.groups = groups
        self.view = {}
        self.error = None
        db = ledger.db
        db.executescript("""
            CREATE TABLE IF NOT EXISTS shadow_subject_budget (
                singleton INTEGER PRIMARY KEY CHECK(singleton=1), body TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS shadow_subject_epochs (epoch INTEGER PRIMARY KEY);
        """)
        with db:
            if db.execute("SELECT 1 FROM shadow_subject_budget WHERE singleton=1").fetchone() is None:
                initial = self.pack(self.latest(), 0, dict.fromkeys(groups, 0.0))
                db.execute("INSERT INTO shadow_subject_budget VALUES (1,?)", (encode(initial),))
            db.execute("INSERT INTO shadow_subject_epochs VALUES (?)", (ledger.epoch,))
            ledger.audit("shadow_subject_budget_enabled", epoch=ledger.epoch)

    def latest(self):
        return self.ledger.db.execute("SELECT COALESCE(max(position),0) FROM shadow_applied").fetchone()[0]

    def pack(self, cursor, updates, scores):
        return seal({"format": FORMAT, "groups": self.groups, "cursor": cursor, "updates": updates, "scores": scores})

    def load(self, latest):
        raw = self.ledger.db.execute("SELECT body FROM shadow_subject_budget WHERE singleton=1").fetchone()
        if raw is None:
            raise ValueError("missing subject-budget checkpoint")
        body = checked_body(json.loads(raw["body"]))
        if body["format"] != FORMAT or body["groups"] != self.groups:
            raise ValueError("subject-budget checkpoint enrollment mismatch")
        cursor, updates, scores = body["cursor"], body["updates"], body["scores"]
        if type(cursor) is not int or type(updates) is not int or not 0 <= updates <= cursor <= latest:
            raise ValueError("invalid subject-budget receipt cursor")
        if scores.keys() != self.groups.keys() or not all(type(score) in {int, float} and abs(score) <= 1 for score in scores.values()):
            raise ValueError("invalid subject-budget weights")
        return cursor, updates, scores

    def advance(self):
        db = self.ledger.db
        try:
            with db:
                latest = self.latest()
                cursor, updates, scores = self.load(latest)
                for row in db.execute("""
                    SELECT shadow_applied.candidate FROM shadow_applied
                    JOIN receipts ON receipts.id=shadow_applied.candidate
                    JOIN shadow_subject_epochs ON shadow_subject_epochs.epoch=json_extract(receipts.body,'$.epoch')
                    WHERE shadow_applied.position>? AND shadow_applied.position<=?
                    ORDER BY shadow_applied.position
                """, (cursor, latest)):
                    subject, target = verified_observation(self.ledger, row["candidate"], self.groups)
                    scores[subject] = update_subject_score(scores[subject], target)
                    updates += 1
                if latest != cursor:
                    checkpoint = self.pack(latest, updates, scores)
                    db.execute("UPDATE shadow_subject_budget SET body=? WHERE singleton=1", (encode(checkpoint),))
            self.view = {"cursor": latest, "updates": updates, "sha256": seal({"scores": scores, "updates": updates})["sha256"],
                         "p_found": {subject: probability(score) for subject, score in scores.items()}}
            self.error = None
        except (sqlite3.Error, ValueError, KeyError, TypeError, AttributeError) as error:
            self.error = str(error)

    def status(self):
        return {**self.view, "last_error": self.error}
