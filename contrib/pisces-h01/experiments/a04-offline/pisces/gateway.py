"""A04 single-outbound gateway and its isolated side-effect adapter."""

from contextlib import closing
import json
import shutil
from time import time
from uuid import uuid4

from .control import Denied
from .runtime import fault
from .storage import database, digest, encode, sqlite_runtime, transaction


GENERATION = "pisces-s0/a04-gateway-1"
DEDUP_SECONDS = 30
DEDUP_SCOPE = "simulator:dedupe:v1"
SIGNED_TTL = 120
DISK_RESERVE_BYTES = 64 * 2**20
CAPABILITIES = {"dedupe": "idempotency only", "lookup": "authoritative lookup only", "draft": "local draft"}
IDENTITY = ("run_id", "executor_epoch", "action_id", "call_id", "generation", "expected_rev", "payload_digest")


class Simulator:
    """A separate SQLite database models effects outside the gateway transaction."""

    def __init__(self, path):
        self.path = path
        with closing(database(path)) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS simulated_effect (
                ordinal INTEGER PRIMARY KEY, effect_key TEXT NOT NULL, adapter TEXT NOT NULL, payload_digest TEXT NOT NULL,
                external_ref TEXT UNIQUE NOT NULL, at REAL NOT NULL
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS sim_key ON simulated_effect(effect_key, adapter)")

    def deliver(self, adapter, effect_key, payload_digest, now):
        if adapter not in ("dedupe", "lookup"):
            raise Denied("当前适配器只允许草稿")
        with closing(database(self.path)) as db, transaction(db):
            previous = db.execute("""SELECT * FROM simulated_effect WHERE effect_key=? AND adapter=?
                                    ORDER BY ordinal DESC LIMIT 1""", (effect_key, adapter)).fetchone()
            if adapter == "dedupe" and previous and now < previous["at"] + DEDUP_SECONDS:
                if previous["payload_digest"] != payload_digest:
                    raise Denied("模拟后端已绑定另一负载")
                return previous["external_ref"]
            result = "sim:" + uuid4().hex
            db.execute("INSERT INTO simulated_effect(effect_key,adapter,payload_digest,external_ref,at) VALUES (?,?,?,?,?)",
                       (effect_key, adapter, payload_digest, result, now))
            return result

    def lookup(self, effect_key, payload_digest):
        with closing(database(self.path)) as db:
            rows = db.execute("""SELECT external_ref, payload_digest FROM simulated_effect
                                WHERE effect_key=? AND adapter='lookup' LIMIT 2""", (effect_key,)).fetchall()
        if len(rows) == 1 and rows[0]["payload_digest"] == payload_digest:
            return rows[0]["external_ref"]
        return None


class Gateway:
    def __init__(self, control, run_id, clock=time, free_space=None):
        self.control = control
        self.path = control.path
        self.run_id = run_id
        self.clock = clock
        self.free_space = free_space or (lambda: shutil.disk_usage(self.path.parent).free)
        with closing(database(self.path)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS gateway_owner (
                    id INTEGER PRIMARY KEY CHECK(id=1), run_id TEXT NOT NULL, epoch INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS gateway_action (
                    action_id TEXT PRIMARY KEY, effect_key TEXT UNIQUE NOT NULL, backend TEXT NOT NULL,
                    payload TEXT NOT NULL, payload_digest TEXT NOT NULL, policy_epoch INTEGER NOT NULL,
                    expires_at REAL NOT NULL, status TEXT NOT NULL, external_ref TEXT
                );
                CREATE TABLE IF NOT EXISTS gateway_call (
                    call_id TEXT PRIMARY KEY, action_id TEXT NOT NULL, run_id TEXT NOT NULL, executor_epoch INTEGER NOT NULL,
                    generation TEXT NOT NULL, signed_at REAL NOT NULL, dispatched_at REAL
                );
                CREATE INDEX IF NOT EXISTS gateway_call_action ON gateway_call(action_id);
                CREATE TABLE IF NOT EXISTS gateway_dedup_window (
                    action_id TEXT PRIMARY KEY, scope TEXT NOT NULL, expires_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS gateway_reply (
                    call_id TEXT PRIMARY KEY, reply_digest TEXT NOT NULL, external_ref TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS gateway_settlement (
                    ordinal INTEGER PRIMARY KEY, action_id TEXT UNIQUE NOT NULL, call_id TEXT NOT NULL,
                    body TEXT NOT NULL, consumed_at REAL, ledger_only INTEGER
                );
                CREATE TABLE IF NOT EXISTS gateway_quarantine (
                    ordinal INTEGER PRIMARY KEY, reply_digest TEXT UNIQUE NOT NULL, reason TEXT NOT NULL
                );
            """)
            with transaction(db):
                owner = db.execute("SELECT run_id, epoch FROM gateway_owner WHERE id=1").fetchone()
                self.executor_epoch = owner["epoch"] if owner and owner["run_id"] == run_id else (
                    owner["epoch"] + 1 if owner else 1
                )
                db.execute("INSERT OR REPLACE INTO gateway_owner VALUES (1, ?, ?)", (run_id, self.executor_epoch))
        self.backend = Simulator(self.path.parent / "gateway-simulator.sqlite3")

    def recent(self):
        with closing(database(self.path)) as db:
            return [dict(row) for row in db.execute(
                "SELECT action_id, backend, status, external_ref FROM gateway_action ORDER BY rowid DESC LIMIT 128"
            )]

    def action(self, action_id):
        if not isinstance(action_id, str) or len(action_id) != 64:
            raise ValueError("无效的网关动作 ID")
        with closing(database(self.path)) as db:
            row = db.execute("SELECT * FROM gateway_action WHERE action_id=?", (action_id,)).fetchone()
            if row is None:
                raise Denied("未找到网关动作")
            return dict(row)

    def register(self, payload, adapter, epoch):
        if (not isinstance(adapter, str) or adapter not in CAPABILITIES or payload["scope"] != "synthetic"
                or payload["operation"] != "record"):
            raise Denied("网关只接受列出的合成适配器")
        key = digest(encode([payload["operation"], payload["subject_ref"], payload["expected_rev"], payload["evidence_ref"]]))
        wire = encode(payload)
        status = "DRAFT" if adapter == "draft" else "PREPARED"
        with closing(database(self.path)) as db, transaction(db):
            existing = db.execute("SELECT * FROM gateway_action WHERE effect_key=?", (key,)).fetchone()
            if existing:
                if existing["payload_digest"] == digest(wire) and existing["backend"] == adapter:
                    return existing["action_id"]
                raise Denied("同一业务效果键已绑定不同负载或适配器")
            self.control._authorize(db, epoch, time() + SIGNED_TTL)
            db.execute("INSERT INTO gateway_action VALUES (?,?,?,?,?,?,?,?,NULL)",
                       (key, key, adapter, wire, digest(wire), epoch, time() + SIGNED_TTL, status))
        return key

    def _guard(self, db, action):
        owner = db.execute("SELECT run_id,epoch FROM gateway_owner WHERE id=1").fetchone()
        if (owner["run_id"], owner["epoch"]) != (self.run_id, self.executor_epoch):
            raise Denied("旧网关代已失效")
        self.control._authorize(db, action["policy_epoch"], action["expires_at"])
        if not sqlite_runtime()["wal_reset_fixed"]:
            raise Denied("SQLite 未达到 A04 WAL 修复门槛")
        if self.free_space() < DISK_RESERVE_BYTES:
            raise Denied("磁盘落盘余量不足，暂停新签出")

    def _sign(self, action_id, retry):
        with closing(database(self.path)) as db, transaction(db):
            action = db.execute("SELECT * FROM gateway_action WHERE action_id=?", (action_id,)).fetchone()
            self._guard(db, action)
            attempts = db.execute("""SELECT * FROM gateway_call WHERE action_id=?
                                   ORDER BY rowid""", (action_id,)).fetchall()
            if retry:
                original_at = attempts[0]["dispatched_at"] if attempts else None
                if (action["backend"] != "dedupe" or action["status"] != "UNKNOWN" or len(attempts) != 1
                        or not self._dedup_open(db, action_id, original_at, self.clock())):
                    raise Denied("无有效去重保证或重试预算已用完")
            elif action["status"] != "PREPARED" or attempts:
                raise Denied("动作已签出，须先核销")
            call_id = uuid4().hex
            db.execute("INSERT INTO gateway_call VALUES (?,?,?,?,?,?,NULL)",
                       (call_id, action_id, self.run_id, self.executor_epoch, GENERATION, self.clock()))
            db.execute("UPDATE gateway_action SET status='SIGNED' WHERE action_id=?", (action_id,))
            return call_id

    @staticmethod
    def _dedup_open(db, action_id, original_at, now):
        window = db.execute("SELECT scope,expires_at FROM gateway_dedup_window WHERE action_id=?",
                            (action_id,)).fetchone()
        return (window is not None and window["scope"] == DEDUP_SCOPE and original_at is not None
                and original_at <= now < min(window["expires_at"], original_at + DEDUP_SECONDS))

    def dispatch(self, action_id, *, retry=False, crash=None):
        action = self.action(action_id)
        if not retry and action["status"] in ("DRAFT", "DONE"):
            return action
        fault("gateway-before-sign", crash)
        call_id = self._sign(action_id, retry)
        fault("gateway-after-sign", crash)
        at = self.clock()
        with closing(database(self.path)) as db, transaction(db):
            current = db.execute("SELECT * FROM gateway_action WHERE action_id=?", (action_id,)).fetchone()
            if current["status"] == "DONE":
                return dict(current)
            self._guard(db, current)
            if current["status"] != "SIGNED":
                raise Denied("网关动作签出状态已变化")
            # The retry window is anchored to the first dispatched call, and is checked
            # again at the dispatch boundary.
            if retry:
                first = db.execute("SELECT min(dispatched_at) FROM gateway_call WHERE action_id=?", (action_id,)).fetchone()[0]
                if not self._dedup_open(db, action_id, first, at):
                    raise Denied("后端去重承诺已变或期限已届满")
            elif action["backend"] == "dedupe":
                db.execute("INSERT INTO gateway_dedup_window VALUES (?,?,?)",
                           (action_id, DEDUP_SCOPE, at + DEDUP_SECONDS))
            db.execute("UPDATE gateway_call SET dispatched_at=? WHERE call_id=?", (at, call_id))
            db.execute("UPDATE gateway_action SET status='UNKNOWN' WHERE action_id=?", (action_id,))
        fault("gateway-after-dispatch", crash)
        external_ref = self.backend.deliver(action["backend"], action["effect_key"], action["payload_digest"], at)
        fault("gateway-after-effect", crash)
        self.receive(self.receipt_for(call_id, external_ref))
        fault("gateway-after-receipt", crash)
        return self.action(action_id)

    def receipt_for(self, call_id, external_ref):
        with closing(database(self.path)) as db:
            call = db.execute("SELECT * FROM gateway_call WHERE call_id=?", (call_id,)).fetchone()
            action = db.execute("SELECT * FROM gateway_action WHERE action_id=?", (call["action_id"],)).fetchone()
        payload = json.loads(action["payload"])
        return {key: call[key] for key in IDENTITY[:-2]} | {
            "expected_rev": payload["expected_rev"], "payload_digest": action["payload_digest"],
            "external_ref": external_ref,
        }

    @staticmethod
    def _quarantine(db, wire, reason):
        db.execute("INSERT OR IGNORE INTO gateway_quarantine(reply_digest,reason) VALUES (?,?)", (digest(wire), reason))
        return "quarantined"

    def receive(self, reply):
        wire = encode(reply)
        with closing(database(self.path)) as db, transaction(db):
            if (not isinstance(reply, dict) or set(reply) != set(IDENTITY) | {"external_ref"}
                    or not all(isinstance(reply[key], str) and 0 < len(reply[key]) <= 128 for key in (
                        "run_id", "action_id", "call_id", "generation", "payload_digest", "external_ref"))
                    or any(type(reply[key]) is not int for key in ("executor_epoch", "expected_rev"))):
                return self._quarantine(db, wire, "invalid receipt shape")
            call = db.execute("SELECT * FROM gateway_call WHERE call_id=?", (reply["call_id"],)).fetchone()
            if call is None or call["dispatched_at"] is None:
                return self._quarantine(db, wire, "no dispatched parent")
            action = db.execute("SELECT * FROM gateway_action WHERE action_id=?", (call["action_id"],)).fetchone()
            if (any(call[key] != reply[key] for key in IDENTITY[:-2])
                    or json.loads(action["payload"])["expected_rev"] != reply["expected_rev"]
                    or action["payload_digest"] != reply["payload_digest"]):
                return self._quarantine(db, wire, "parent identity or payload mismatch")
            previous = db.execute("SELECT reply_digest FROM gateway_reply WHERE call_id=?", (reply["call_id"],)).fetchone()
            if previous:
                return "duplicate" if previous["reply_digest"] == digest(wire) else self._quarantine(
                    db, wire, "conflicting reply for call"
                )
            if action["external_ref"] and action["external_ref"] != reply["external_ref"]:
                return self._quarantine(db, wire, "conflicting external reference for effect")
            db.execute("INSERT INTO gateway_reply VALUES (?,?,?)", (reply["call_id"], digest(wire), reply["external_ref"]))
            if action["external_ref"]:
                return "duplicate_effect"
            db.execute("INSERT INTO gateway_settlement(action_id,call_id,body) VALUES (?,?,?)",
                       (reply["action_id"], reply["call_id"], wire))
            db.execute("UPDATE gateway_action SET status='DONE',external_ref=? WHERE action_id=?",
                       (reply["external_ref"], reply["action_id"]))
            return "matched"

    def reconcile(self, action_id):
        action = self.action(action_id)
        if action["status"] not in ("SIGNED", "UNKNOWN"):
            return action
        with closing(database(self.path)) as db:
            calls = db.execute("SELECT * FROM gateway_call WHERE action_id=? ORDER BY rowid", (action_id,)).fetchall()
        sent = [row for row in calls if row["dispatched_at"] is not None]
        if not sent:
            if calls and calls[-1]["executor_epoch"] != self.executor_epoch:
                with closing(database(self.path)) as db:
                    db.execute("UPDATE gateway_action SET status='NOT_SENT' WHERE action_id=? AND status='SIGNED'",
                               (action_id,))
            return self.action(action_id)
        if action["backend"] == "lookup":
            ref = self.backend.lookup(action["effect_key"], action["payload_digest"])
            if ref:
                self.receive(self.receipt_for(sent[-1]["call_id"], ref))
        with closing(database(self.path)) as db:
            db.execute("UPDATE gateway_action SET status='UNKNOWN' WHERE action_id=? AND status='SIGNED'", (action_id,))
        return self.action(action_id)

    def pending(self):
        with closing(database(self.path)) as db:
            return [dict(row) for row in db.execute(
                "SELECT * FROM gateway_settlement WHERE consumed_at IS NULL ORDER BY ordinal LIMIT 128"
            )]

    def consumed(self, settlement, current_dependency):
        reply = json.loads(settlement["body"])
        with closing(database(self.path)) as db, transaction(db):
            row = db.execute("SELECT policy_epoch FROM gateway_action WHERE action_id=?", (reply["action_id"],)).fetchone()
            policy = self.control._policy(db)
            ledger_only = (not current_dependency or reply["run_id"] != self.run_id
                           or reply["executor_epoch"] != self.executor_epoch or reply["generation"] != GENERATION
                           or row["policy_epoch"] != policy["epoch"] or policy["mode"] != "active")
            db.execute("UPDATE gateway_settlement SET consumed_at=?,ledger_only=? WHERE ordinal=? AND consumed_at IS NULL",
                       (time(), int(ledger_only), settlement["ordinal"]))
