"""Durable, single-writer host for the S0 synthetic environment."""

from contextlib import contextmanager, closing
import json
import os
from time import monotonic_ns, time
from uuid import uuid4

from .control import Control, Denied
from .core import Core, World
from .storage import database, digest, encode, transaction, writer_lock


FORMAT = "pisces-a02/s0-1"
EMPTY = {"objects": {}}
CHECKPOINT_EVERY = 128
PENDING_LIMIT = 256
FAULT_EXIT = 86


def fault(point, selected):
    if point == selected:
        os._exit(FAULT_EXIT)


def public_event(frame):
    expected = {"event_id", "source", "source_epoch", "seq", "kind", "subject_ref", "value", "occurred_at"}
    if not isinstance(frame, dict) or set(frame) - (expected | {"schedule"}):
        raise ValueError("公开事件包含未知字段")
    event = {**frame}
    for key in ("event_id", "source", "subject_ref"):
        if not isinstance(event.get(key), str) or not event[key].strip() or len(event[key]) > 128:
            raise ValueError(f"{key} 必须是 1 至 128 个字符")
    if event["source"].startswith("_"):
        raise ValueError("该来源由宿主保留")
    event.setdefault("source_epoch", 1)
    for key in ("seq", "source_epoch"):
        if type(event.get(key)) is not int or not 1 <= event[key] < 2**63:
            raise ValueError(f"{key} 必须是正整数")
    if event.get("kind") not in ("set", "withdraw", "observe"):
        raise ValueError("未知公开事件类型")
    if not isinstance(event.get("value", ""), str) or len(event.get("value", "")) > 4096:
        raise ValueError("value 最多为 4096 个字符")
    event.setdefault("value", "")
    clock = event.get("occurred_at")
    if clock is not None and (type(clock) not in (int, float) or not 0 <= clock < 1e11):
        raise ValueError("occurred_at 必须是有效的 UTC Unix 时间")
    if "schedule" in event:
        schedule = event["schedule"]
        if event["kind"] != "set" or not isinstance(schedule, dict) or set(schedule) != {
            "due_at", "timezone", "recipient_ref"
        }:
            raise ValueError("定时事件需要 due_at、timezone 和合成 recipient_ref")
        due = schedule["due_at"]
        if type(due) not in (int, float) or not 0 <= due < 1e11:
            raise ValueError("due_at 必须是有效的 UTC Unix 时间")
        for key in ("timezone", "recipient_ref"):
            value = schedule[key]
            if not isinstance(value, str) or not value.strip() or len(value) > 128:
                raise ValueError(f"{key} 必须是 1 至 128 个字符")
    return {**event, "scope": "synthetic", "provenance": "synthetic_observation"}


@contextmanager
def open_runtime(directory, *, schedule_clock=time):
    directory.mkdir(parents=True, exist_ok=True)
    with writer_lock(directory / "writer.lock"):
        control = Control(directory)
        with closing(database(directory / "runtime.sqlite3")) as db:
            yield Runtime(db, control, schedule_clock)


class Runtime:
    def __init__(self, db, control, schedule_clock=time):
        self.db = db
        self.control = control
        self.schedule_clock = schedule_clock
        self.boot = uuid4().hex
        self._gateway = None
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS inbox (
                position INTEGER PRIMARY KEY, event_id TEXT UNIQUE NOT NULL, source TEXT NOT NULL,
                source_epoch INTEGER NOT NULL, seq INTEGER NOT NULL, body TEXT NOT NULL,
                seen_at REAL NOT NULL, monotonic_ns INTEGER NOT NULL, boot TEXT NOT NULL, committed_at REAL,
                UNIQUE (source, source_epoch, seq)
            );
            CREATE TABLE IF NOT EXISTS state_delta (
                cursor INTEGER PRIMARY KEY, parent_hash TEXT NOT NULL, body TEXT NOT NULL, hash TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS checkpoint (
                cursor INTEGER PRIMARY KEY, format TEXT NOT NULL, body TEXT NOT NULL,
                body_hash TEXT NOT NULL, chain_hash TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS intent (
                action_id TEXT PRIMARY KEY, payload TEXT NOT NULL, status TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS intent_object ON intent(
                json_extract(payload, '$.object_ref'), json_extract(payload, '$.expected_rev')
            );
            CREATE TABLE IF NOT EXISTS semantic_ticket (
                id TEXT PRIMARY KEY, ticket TEXT NOT NULL, status TEXT NOT NULL, result TEXT
            );
            CREATE TABLE IF NOT EXISTS semantic_receipt (
                ticket_id TEXT PRIMARY KEY, received_at REAL NOT NULL, status TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS clock_segment (
                boot TEXT PRIMARY KEY, opened_at REAL NOT NULL, monotonic_ns INTEGER NOT NULL,
                previous_observation_at REAL
            );
        """)
        try:
            self._restore()
        except RuntimeError:
            if self.control.status()["mode"] != "terminated":
                self.control.change("pause")
            raise
        previous = self.db.execute("SELECT max(seen_at) FROM inbox").fetchone()[0]
        self.db.execute("INSERT INTO clock_segment VALUES (?, ?, ?, ?)",
                        (self.boot, time(), monotonic_ns(), previous))
        self.db.execute("UPDATE semantic_ticket SET status='interrupted' WHERE status IN ('pending','running')")
        self.drain()
        self.reconcile(abandon=True)
        if (self.control.path.parent / "gateway-simulator.sqlite3").is_file():
            self.sync_gateway()

    @property
    def gateway(self):
        if self._gateway is None:
            from .gateway import Gateway
            self._gateway = Gateway(self.control, self.boot)
        return self._gateway

    def _gateway_view(self, subject, revision):
        if not isinstance(subject, str) or type(revision) is not int:
            raise ValueError("合成网关动作需要主题和整数版本")
        self.drain()
        if {"op": "record", "object_ref": subject, "expected_rev": revision} not in self.candidates():
            raise Denied("合成动作的依赖已变、尚未到期或有来源缺口")
        return self.state["objects"][subject]

    def prepare_simulation(self, subject, revision, adapter):
        item = self._gateway_view(subject, revision)
        payload = {"scope": "synthetic", "operation": "record", "subject_ref": subject,
                   "expected_rev": revision, "evidence_ref": item["event_id"], "value": item["value"]}
        return self.gateway.register(payload, adapter, self.control.status()["epoch"])

    def send_simulation(self, subject, revision, adapter, crash=None):
        action_id = self.prepare_simulation(subject, revision, adapter)
        action = self.gateway.dispatch(action_id, crash=crash)
        self.sync_gateway()
        return self.gateway_status(action)

    def retry_simulation(self, action_id):
        action = self.gateway.reconcile(action_id)
        payload = json.loads(action["payload"])
        item = self._gateway_view(payload["subject_ref"], payload["expected_rev"])
        if item["event_id"] != payload["evidence_ref"]:
            raise Denied("网关证据来源已变化")
        action = self.gateway.dispatch(action_id, retry=True)
        self.sync_gateway()
        return self.gateway_status(action)

    def reconcile_simulation(self, action_id):
        action = self.gateway.reconcile(action_id)
        self.sync_gateway()
        return self.gateway_status(action)

    @staticmethod
    def gateway_status(action):
        return {key: action[key] for key in ("action_id", "status", "effect_key", "backend", "external_ref")}

    def sync_gateway(self):
        self.drain()
        while pending := self.gateway.pending():
            for entry in pending:
                reply = json.loads(entry["body"])
                action = self.gateway.action(reply["action_id"])
                payload = json.loads(action["payload"])
                subject = payload["subject_ref"]
                item = self.state["objects"].get(subject)
                matched = (item is not None and not item["withdrawn"] and item["rev"] == payload["expected_rev"]
                           and item["event_id"] == payload["evidence_ref"])
                event = {"event_id": "gateway:" + reply["action_id"], "source": "_gateway",
                         "source_epoch": 1, "seq": entry["ordinal"], "kind": "gateway_receipt",
                         "subject_ref": subject, "scope": "synthetic", "provenance": "tool_receipt",
                         "value": "settled", "reply": reply}
                self._enqueue(event)
                self.drain()
                self.gateway.consumed(entry, matched)

    def _restore(self):
        genesis = digest(FORMAT)
        if not self.db.execute("SELECT 1 FROM checkpoint LIMIT 1").fetchone():
            if self.db.execute("SELECT 1 FROM state_delta LIMIT 1").fetchone():
                raise RuntimeError("检查点缺失，宿主已暂停")
            self.db.execute("INSERT INTO checkpoint VALUES (0, ?, ?, ?, ?)",
                            (FORMAT, encode(EMPTY), digest(encode(EMPTY)), genesis))
        if self.db.execute("""
            SELECT 1 FROM inbox AS i LEFT JOIN state_delta AS d ON d.cursor=i.position
            WHERE (i.committed_at IS NULL) != (d.cursor IS NULL)
            UNION ALL SELECT 1 FROM state_delta AS d LEFT JOIN inbox AS i ON i.position=d.cursor
            WHERE i.position IS NULL LIMIT 1
        """).fetchone():
            raise RuntimeError("已确认事件与状态增量不一致，宿主已暂停")
        for check in self.db.execute("SELECT * FROM checkpoint ORDER BY cursor DESC"):
            if check["format"] != FORMAT:
                raise RuntimeError("状态格式或模型指纹不兼容，宿主已暂停")
            if check["body_hash"] != digest(check["body"]):
                continue
            cursor, head = check["cursor"], check["chain_hash"]
            anchor = self.db.execute("SELECT hash FROM state_delta WHERE cursor=?", (cursor,)).fetchone()
            if (anchor["hash"] if anchor else genesis if cursor == 0 else None) != head:
                continue
            body = check["body"]
            for row in self.db.execute("SELECT * FROM state_delta WHERE cursor>? ORDER BY cursor", (cursor,)):
                expected = digest(encode([head, row["cursor"], row["body"]]))
                if row["cursor"] != cursor + 1 or row["parent_hash"] != head or row["hash"] != expected:
                    raise RuntimeError(f"状态链损坏，最后可信游标 {cursor}，宿主已暂停")
                cursor, head, body = row["cursor"], expected, row["body"]
            try:
                state = Core.restore(body)
            except ValueError as error:
                raise RuntimeError(f"状态载荷损坏，游标 {cursor}，宿主已暂停") from error
            self.cursor, self.head, self.state = cursor, head, state
            return
        raise RuntimeError("没有一致的检查点，宿主已暂停")

    def accept(self, frame):
        if self.control.status()["mode"] == "terminated":
            raise Denied("宿主已永久终止")
        return self._enqueue(public_event(frame))

    def _enqueue(self, event):
        body = encode(event)
        with transaction(self.db):
            existing = self.db.execute("SELECT position, body FROM inbox WHERE event_id=?", (event["event_id"],)).fetchone()
            if existing:
                if existing["body"] != body:
                    raise ValueError("event_id 对应的内容发生冲突")
                return existing["position"]
            if self.db.execute("SELECT 1 FROM inbox WHERE source=? AND source_epoch=? AND seq=?",
                               (event["source"], event["source_epoch"], event["seq"])).fetchone():
                raise ValueError("来源序号已对应另一事件")
            pending = self.db.execute("SELECT count(*) FROM inbox WHERE position>?", (self.cursor,)).fetchone()[0]
            if pending >= PENDING_LIMIT:
                raise Denied("持久收件队列已满，请重试")
            cursor = self.db.execute(
                """INSERT INTO inbox(event_id, source, source_epoch, seq, body, seen_at, monotonic_ns, boot)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (event["event_id"], event["source"], event["source_epoch"], event["seq"],
                 body, time(), monotonic_ns(), self.boot),
            )
            return cursor.lastrowid

    def drain(self, crash=None):
        while True:
            row = self.db.execute("SELECT * FROM inbox WHERE position>? ORDER BY position LIMIT 1", (self.cursor,)).fetchone()
            if row is None:
                return
            event = json.loads(row["body"])
            state = Core.observe(self.state, event, row["seen_at"])
            cursor, body = row["position"], Core.export(state)
            head = digest(encode([self.head, cursor, body]))
            with transaction(self.db):
                self.db.execute("INSERT INTO state_delta VALUES (?, ?, ?, ?)", (cursor, self.head, body, head))
                self.db.execute("UPDATE inbox SET committed_at=? WHERE position=?", (time(), cursor))
                if event["kind"] == "receipt":
                    self.db.execute("UPDATE intent SET status='completed' WHERE action_id=?", (event["action_id"],))
                if cursor % CHECKPOINT_EVERY == 0:
                    self.db.execute("INSERT INTO checkpoint VALUES (?, ?, ?, ?, ?)",
                                    (cursor, FORMAT, body, digest(body), head))
                    self.db.execute("DELETE FROM checkpoint WHERE cursor NOT IN "
                                    "(SELECT cursor FROM checkpoint ORDER BY cursor DESC LIMIT 3)")
                fault("before-state-commit", crash)
            self.state, self.cursor, self.head = state, cursor, head
            fault("after-state-commit", crash)

    def gaps(self):
        return [dict(row) for row in self.db.execute("""
            SELECT source, source_epoch, max(seq) AS highest, count(*) AS received FROM inbox
            WHERE substr(source, 1, 1) != '_'
            GROUP BY source, source_epoch HAVING max(seq) != count(*)
        """)]

    def status(self):
        policy = self.control.status()
        state = {"format": FORMAT, "cursor": self.cursor, "checkpoint_hash": self.head,
                 "boot": self.boot, "objects": self.state["objects"], "gaps": self.gaps(), **policy}
        if policy["mode"] != "active":
            state["grade"] = "D0"
        else:
            state["grade"] = "D1" if policy["resource"] == "low" else "D2"
        return state

    def candidates(self, *, planning=False):
        return Core.candidates(self.state, self.control.status()["mode"] == "active" and not self.gaps(),
                               None if planning else self.schedule_clock())

    def prepare(self, subject, expected_rev, ttl=60):
        if not isinstance(subject, str) or type(expected_rev) is not int:
            raise ValueError("动作需要主题和整数版本")
        if type(ttl) not in (int, float) or not 0 < ttl <= 300:
            raise ValueError("动作 TTL 必须在 0 至 300 秒之间")
        self.drain()
        candidate = {"op": "record", "object_ref": subject, "expected_rev": expected_rev}
        if candidate not in self.candidates(planning=True):
            raise Denied("动作不在当前合法候选中")
        item = self.state["objects"][subject]
        epoch = self.control.status()["epoch"]
        for row in self.db.execute(
            """SELECT * FROM intent WHERE status IN ('prepared','completed')
               AND json_extract(payload, '$.object_ref')=? AND json_extract(payload, '$.expected_rev')=?""",
            (subject, expected_rev),
        ):
            earlier = json.loads(row["payload"])
            if row["status"] == "completed" or (
                earlier["epoch"] == epoch and earlier["expires_at"] > time()
            ):
                return earlier
        action = uuid4().hex
        intent = {"action_id": action, **candidate, "epoch": epoch, "scope": "synthetic",
                  "preconditions": {"not_withdrawn": True, "no_source_gap": True},
                  "prediction_ref": World.predict(candidate), "risk": "T0", "estimated_cost": 0,
                  "expires_at": time() + ttl, "value": item["value"], "evidence_refs": [item["event_id"]]}
        if "schedule" in item:
            intent["schedule"] = item["schedule"]
        self.db.execute("INSERT INTO intent VALUES (?, ?, 'prepared')", (action, encode(intent)))
        return intent

    def execute(self, action, crash=None):
        self.drain()
        row = self.db.execute("SELECT * FROM intent WHERE action_id=?", (action,)).fetchone()
        if row is None:
            raise Denied("未找到持久化意图")
        if row["status"] == "completed":
            return "completed"
        if row["status"] != "prepared":
            raise Denied("动作已终止，须重新生成当前许可下的候选")
        intent = json.loads(row["payload"])
        candidate = {key: intent[key] for key in ("op", "object_ref", "expected_rev")}
        if candidate in self.candidates(planning=True) and candidate not in self.candidates():
            raise Denied("动作尚未到期或控制状态已变化")
        try:
            if candidate not in self.candidates():
                raise Denied("对象版本已变、已撤回或有来源缺口")
            fault("before-sign", crash)
            self.control.sign(intent)
            fault("after-sign", crash)
            self.control.perform(intent)
        except Denied:
            self.db.execute("UPDATE intent SET status='denied' WHERE action_id=?", (action,))
            # A pause between signing and the effect leaves a signed-only permit.
            self.control.abandon_intent(action)
            raise
        fault("after-effect", crash)
        self.reconcile()
        return "completed"

    def run_due(self):
        self.drain()
        completed = []
        for candidate in self.candidates():
            subject = candidate.get("object_ref")
            if subject is not None and "schedule" in self.state["objects"][subject]:
                intent = self.prepare(subject, candidate["expected_rev"])
                completed.append({"action_id": intent["action_id"], "subject_ref": subject,
                                  "status": self.execute(intent["action_id"])})
        return completed

    def reconcile(self, abandon=False, replay=False):
        after = 0 if replay else self.db.execute(
            "SELECT coalesce(max(seq),0) FROM inbox WHERE source='_executor'"
        ).fetchone()[0]
        effects = self.control.reconcile(after, abandon)
        for effect in effects:
            action = effect["action_id"]
            event = {"event_id": "receipt:" + action, "source": "_executor", "source_epoch": 1,
                     "seq": effect["ordinal"], "kind": "receipt", "subject_ref": effect["subject"],
                     "action_id": action, "expected_rev": effect["revision"], "occurred_at": effect["at"],
                     "scope": "synthetic", "provenance": "tool_receipt", "value": "applied"}
            self._enqueue(event)
            self.drain()
        if abandon:
            with closing(database(self.control.path)) as control_db:
                abandoned = control_db.execute("SELECT action_id FROM permits WHERE status='abandoned'")
                self.db.executemany("UPDATE intent SET status='abandoned' WHERE action_id=? AND status='prepared'",
                                    [(row["action_id"],) for row in abandoned])
        return len(effects)

    def ticket(self, subject, ttl, scope, limit):
        if scope != "synthetic":
            raise Denied("当前在线语义只接收主动标记的合成对象")
        if type(ttl) not in (int, float) or not 0 < ttl <= 120:
            raise ValueError("语义 TTL 必须在 0 至 120 秒之间")
        if not isinstance(subject, str) or not (item := self.state["objects"].get(subject)) or item["withdrawn"]:
            raise Denied("没有可咨询的合成对象")
        if self.gaps():
            raise Denied("来源有缺口")
        ticket = {"id": uuid4().hex, "source": "chatgpt", "scope": scope, "subject": subject,
                  "epoch": self.control.status()["epoch"], "expires_at": time() + ttl,
                  "revision": item["rev"], "evidence_ref": item["event_id"]}
        self.db.execute("INSERT INTO semantic_ticket VALUES (?, ?, 'pending', NULL)", (ticket["id"], encode(ticket)))
        try:
            self.control.reserve_consultation(ticket, self.boot, limit)
        except Denied:
            self.finish_ticket(ticket["id"], "denied")
            raise
        self.db.execute("UPDATE semantic_ticket SET status='running' WHERE id=?", (ticket["id"],))
        return ticket, item["value"]

    def ticket_current(self, ticket):
        item = self.state["objects"].get(ticket["subject"])
        if item is None or item["withdrawn"] or item["rev"] != ticket["revision"] or self.gaps():
            return False
        try:
            self.control.allow_consultation(ticket)
        except Denied:
            return False
        return True

    def finish_ticket(self, ticket_id, status, result=None):
        row = self.db.execute("SELECT ticket FROM semantic_ticket WHERE id=? AND status IN ('pending','running')",
                              (ticket_id,)).fetchone()
        if row is None:
            return None
        expires_at = json.loads(row["ticket"])["expires_at"]
        status = self.control.finish_consultation(ticket_id, status, expires_at)
        self.db.execute("UPDATE semantic_ticket SET status=?, result=? WHERE id=?",
                        (status, encode(result) if result is not None and status != "stale" else None, ticket_id))
        return status

    def receive_advice(self, ticket_id, hypothesis):
        """Return and record at most one arriving reply for a known consultation."""
        if not isinstance(hypothesis, str) or not hypothesis.strip() or len(hypothesis) > 1024:
            raise ValueError("无效建议")
        row = self.db.execute("SELECT ticket, status FROM semantic_ticket WHERE id=?", (ticket_id,)).fetchone()
        if row is None or self.db.execute("SELECT 1 FROM semantic_receipt WHERE ticket_id=?", (ticket_id,)).fetchone():
            return None
        ticket = json.loads(row["ticket"])
        notify = row["status"] == "running"
        status = "stale"
        result = None
        if notify and self.ticket_current(ticket):
            status = "received"
            result = {"hypothesis": hypothesis, "evidence_refs": [ticket["evidence_ref"]],
                      "dependencies": {ticket["subject"]: ticket["revision"]}, "scope": ticket["scope"]}
        with transaction(self.db):
            if notify:
                status = self.finish_ticket(ticket_id, status, result)
            self.db.execute("INSERT INTO semantic_receipt VALUES (?, ?, ?)", (ticket_id, time(), status))
        return {"status": status, "notify": notify, **(result if status == "received" else {})}
