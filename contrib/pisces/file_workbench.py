"""Sandboxed file effects and the local signout/reconciliation boundary."""

import hashlib
import json
import os
import secrets
import tempfile

from ledger import encode

FILE_MODES = ("keyed", "query", "draft")
RETRY_WINDOW = 30


def fingerprint(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


class FileWorld:
    def __init__(self, directory, mode):
        if mode not in FILE_MODES:
            raise ValueError("invalid file workbench mode")
        self.directory = directory
        self.mode = mode
        directory.mkdir(mode=0o700, exist_ok=True)
        info = directory.stat()
        if directory.is_symlink() or info.st_uid != os.getuid() or info.st_mode & 0o077:
            raise ValueError("file workbench directory must be private and must not be a symlink")

    def lookup(self, issue):
        paths = list(self.directory.glob(f"{issue['key']}.*.json"))
        if not paths:
            return None
        if len(paths) != 1:
            raise ValueError("ambiguous file effect")
        witness = json.loads(paths[0].read_text())
        if witness != self.witness(issue):
            raise ValueError("file effect provenance mismatch")
        return witness

    @staticmethod
    def witness(issue):
        return {field: issue[field] for field in ("key", "digest", "run_id", "candidate", "epoch", "call_id")} | {
            "observed": "backup_prepared"
        }

    def execute(self, issue):
        if self.mode == "draft":
            raise ValueError("draft-only workbench has no writer")
        name = "keyed" if self.mode == "keyed" else secrets.token_hex(8)
        target = self.directory / f"{issue['key']}.{name}.json"
        witness = self.witness(issue)
        with tempfile.NamedTemporaryFile(mode="w", dir=self.directory, prefix=".pending-") as temporary:
            temporary.write(encode(witness) + "\n")
            temporary.flush()
            os.fsync(temporary.fileno())
            try:
                os.link(temporary.name, target)
            except FileExistsError:
                if self.mode != "keyed":
                    raise
                witness = self.lookup(issue)
                if witness is None:
                    raise ValueError("file effect disappeared during keyed execution")
            directory_fd = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        return witness


class FileGateway:
    def __init__(self, ledger, world):
        self.ledger = ledger
        self.db = ledger.db
        self.world = world
        ledger.gateway = self

    @classmethod
    def open(cls, ledger, state, mode=None, budget=None):
        settings = ledger.db.execute("SELECT mode, budget FROM file_workbench WHERE singleton=1").fetchone()
        if settings is None and mode is None:
            if budget is not None:
                raise ValueError("a file budget requires a file workbench")
            return None
        if settings and ((mode is not None and mode != settings["mode"]) or
                         (budget is not None and budget != settings["budget"])):
            raise ValueError("this state already has a different file workbench configuration")
        world = FileWorld(state / "file-effects", settings["mode"] if settings else mode)
        if not settings:
            with ledger.db:
                ledger.db.execute("INSERT INTO file_workbench(singleton,run_id,mode,budget) VALUES (1,?,?,?)",
                                  (secrets.token_hex(16), mode, budget))
        return cls(ledger, world)

    @staticmethod
    def key(subject, expectation):
        return fingerprint(["continue", subject, expectation])

    @staticmethod
    def payload(candidate):
        return {"action": "continue", "subject": candidate["subject"], "expectation": candidate["expectation"],
                "version": candidate["dependencies"]["expectation"]["version"]}

    def settings(self):
        return self.db.execute("SELECT run_id,mode,budget,paused FROM file_workbench WHERE singleton=1").fetchone()

    def signout_count(self):
        return self.db.execute("SELECT count(*) FROM file_signouts").fetchone()[0]

    def issue_row(self, key):
        return self.db.execute("SELECT * FROM file_signouts WHERE key=?", (key,)).fetchone()

    def gate_reason(self, *, new_signout=True):
        settings = self.settings()
        if settings["mode"] == "draft":
            return "file_draft_only"
        if settings["paused"]:
            return "file_paused"
        if new_signout and settings["budget"] is not None and self.signout_count() >= settings["budget"]:
            return "file_budget_exhausted"
        return None

    def available(self, subject, expectation):
        return self.gate_reason() is None and self.issue_row(self.key(subject, expectation)) is None

    def pause(self, now, paused):
        with self.db:
            self.db.execute("UPDATE file_workbench SET paused=? WHERE singleton=1", (int(paused),))
            self.ledger.audit("file_gate", at=now, paused=paused)
        return {"paused": paused}

    def status(self):
        result = dict(self.settings())
        result["paused"] = bool(result["paused"])
        result["signouts"] = [dict(row) for row in self.db.execute(
            "SELECT key,candidate,status,reason,attempts FROM file_signouts ORDER BY rowid")]
        return result

    def checkpoint(self, _point):
        pass  # Replaced only by the isolated fault-injection worker.

    def settle(self, candidate, now):
        subject, expectation = candidate["subject"], candidate["expectation"]
        key = self.key(subject, expectation)
        issue = self.issue_row(key)
        if issue and issue["candidate"] == candidate["id"]:
            return self.recover_one(issue, now)
        self.checkpoint("before-signout")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            reason = self.ledger.refusal(candidate, now) or self.gate_reason()
            if issue or reason:
                return self.ledger.record_receipt(candidate, now, error=reason or "file_effect_pending")
            payload = self.payload(candidate)
            signout = {"key": key, "run_id": self.settings()["run_id"], "candidate": candidate["id"], "epoch": self.ledger.epoch,
                       "call_id": secrets.token_hex(12), "no_retry_after": now + RETRY_WINDOW,
                       "payload": payload, "digest": fingerprint(payload)}
            self.db.execute("INSERT INTO file_signouts(key,candidate,body,status) VALUES (?,?,?,'signed')",
                            (key, signout["candidate"], encode(signout)))
            self.ledger.audit("file_signed", at=now, **signout)
        self.checkpoint("after-signout")
        return self.execute(signout, now)

    def execute(self, issue, now):
        with self.db:
            self.db.execute("UPDATE file_signouts SET attempts=attempts+1 WHERE key=?", (issue["key"],))
            self.ledger.audit("file_dispatch", at=now, key=issue["key"], candidate=issue["candidate"], epoch=self.ledger.epoch)
        try:
            witness = self.world.execute(issue)
        except (OSError, ValueError):
            return self.unknown(issue, now, "file_execution_uncertain")
        self.checkpoint("after-effect")
        return self.accept(issue, witness, now)

    def accept(self, issue, witness, now):
        if witness != self.world.witness(issue):
            return self.unknown(issue, now, "file_receipt_mismatch")
        with self.db:
            self.db.execute("UPDATE file_signouts SET status='received',witness=?,reason=NULL WHERE key=?",
                            (encode(witness), issue["key"]))
            self.ledger.audit("file_received", at=now, key=issue["key"], candidate=issue["candidate"], epoch=self.ledger.epoch)
        self.checkpoint("after-receipt")
        return self.consume(issue, witness, now)

    def consume(self, issue, witness, now):
        candidate = self.ledger.candidate(issue["candidate"])
        payload = self.payload(candidate)
        if (witness != self.world.witness(issue) or issue["digest"] != fingerprint(payload)
                or issue["epoch"] != candidate["epoch"] or issue["run_id"] != self.settings()["run_id"]
                or issue["key"] != self.key(payload["subject"], payload["expectation"])):
            return self.unknown(issue, now, "file_receipt_mismatch")
        with self.db:
            receipt = self.ledger.record_receipt(candidate, now, actual=witness["observed"], effect_key=issue["key"],
                                                 run_id=issue["run_id"], call_id=issue["call_id"],
                                                 issued_epoch=issue["epoch"], recovered=issue["epoch"] != self.ledger.epoch)
            self.db.execute("UPDATE file_signouts SET status='consumed',reason=NULL WHERE key=?", (issue["key"],))
        self.checkpoint("after-consume")
        return receipt

    def unknown(self, issue, now, reason):
        previous = self.issue_row(issue["key"])
        if previous["status"] != "unknown" or previous["reason"] != reason:
            with self.db:
                self.db.execute("UPDATE file_signouts SET status='unknown',reason=? WHERE key=?", (reason, issue["key"]))
                self.ledger.audit("file_unknown", at=now, key=issue["key"], candidate=issue["candidate"], reason=reason)
        return {"status": "unknown", "reason": reason, "effect_key": issue["key"]}

    def recovery_issue(self, row):
        """Validate both original journal entries before using any stored issue fields."""
        key, cid = row["key"], row["candidate"]
        entries = self.db.execute("""
            SELECT kind,body FROM audit
            WHERE CASE WHEN json_valid(body) THEN
                   (kind='prediction' AND json_extract(body,'$.id')=?)
               OR (kind='file_signed' AND (json_extract(body,'$.candidate')=?
                                       OR json_extract(body,'$.key')=?)) END
            ORDER BY seq LIMIT 3
        """, (cid, cid, key)).fetchall()
        if [item["kind"] for item in entries] != ["prediction", "file_signed"]:
            return None
        candidate = self.ledger.candidate(cid)
        if (candidate["action"] != "continue" or candidate["id"] != cid
                or encode(candidate) != entries[0]["body"]):
            return None
        signed = json.loads(entries[1]["body"])
        at = signed.pop("at")
        payload = self.payload(candidate)
        expected = dict(candidate=cid, key=self.key(payload["subject"], payload["expectation"]),
                        epoch=candidate["epoch"], run_id=self.settings()["run_id"],
                        call_id=signed["call_id"], no_retry_after=at + RETRY_WINDOW,
                        payload=payload, digest=fingerprint(payload))
        if (type(at) is not int or expected["key"] != key or encode(expected) != encode(signed)
                or encode(expected) != row["body"]):
            return None
        return expected

    def recover_one(self, row, now, *, retry=False):
        if row["status"] == "consumed":
            return self.ledger.receipt(row["candidate"])
        try:
            issue = self.recovery_issue(row)
        except (KeyError, TypeError, ValueError, AttributeError):
            issue = None
        if issue is None:
            # The body can point at a different signout. Use only the row identity.
            return self.unknown(row, now, "file_signout_unverified")
        if row["status"] == "received":
            try:
                witness = json.loads(row["witness"])
            except (ValueError, TypeError):
                return self.unknown(row, now, "file_receipt_mismatch")
            return self.consume(issue, witness, now)
        try:
            witness = self.world.lookup(issue)
        except (OSError, ValueError):
            return self.unknown(issue, now, "file_lookup_uncertain")
        if witness is not None:
            return self.accept(issue, witness, now)
        if retry and row["status"] == "signed" and self.world.mode == "keyed":
            candidate = self.ledger.candidate(issue["candidate"])
            reason = self.gate_reason(new_signout=False) or self.ledger.refusal(candidate, now, recovering=True)
            if reason:
                return self.unknown(issue, now, reason)
            if now < issue["no_retry_after"] - RETRY_WINDOW:
                return self.unknown(issue, now, "file_clock_reversed")
            if now >= issue["no_retry_after"]:
                return self.unknown(issue, now, "file_key_window_expired")
            if row["attempts"] >= 2:
                return self.unknown(issue, now, "file_retry_exhausted")
            return self.execute(issue, now)
        return self.unknown(issue, now, row["reason"] or "file_effect_unverified")

    def recover(self, now, *, retry=False):
        rows = self.db.execute("SELECT * FROM file_signouts WHERE status!='consumed' ORDER BY rowid").fetchall()
        return [self.recover_one(row, now, retry=retry) for row in rows]
