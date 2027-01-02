"""Independent policy ledger and an isolated, transactional file world."""

from contextlib import closing
from time import time

from .storage import database, encode, transaction


class Denied(RuntimeError):
    """The control plane rejected a request."""


class Control:
    def __init__(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "control.sqlite3"
        if not self.path.exists() and (directory / "runtime.sqlite3").exists():
            raise RuntimeError("控制账本缺失，禁止重建授权")
        with closing(database(self.path)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS policy (
                    id INTEGER PRIMARY KEY CHECK (id = 1), epoch INTEGER NOT NULL,
                    mode TEXT NOT NULL, resource TEXT NOT NULL
                );
                INSERT OR IGNORE INTO policy VALUES (1, 1, 'active', 'normal');
                CREATE TABLE IF NOT EXISTS policy_log (
                    ordinal INTEGER PRIMARY KEY, epoch INTEGER NOT NULL, operation TEXT NOT NULL, at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS permits (
                    action_id TEXT PRIMARY KEY, epoch INTEGER NOT NULL,
                    expires_at REAL NOT NULL, payload TEXT NOT NULL, status TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS virtual_files (
                    subject TEXT PRIMARY KEY, revision INTEGER NOT NULL, content TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS effects (
                    ordinal INTEGER PRIMARY KEY, action_id TEXT UNIQUE NOT NULL,
                    subject TEXT NOT NULL, revision INTEGER NOT NULL, at REAL NOT NULL,
                    UNIQUE (subject, revision)
                );
                CREATE TABLE IF NOT EXISTS consultations (
                    ticket TEXT PRIMARY KEY, boot TEXT NOT NULL, epoch INTEGER NOT NULL,
                    status TEXT NOT NULL, at REAL NOT NULL
                );
            """)

    def status(self):
        with closing(database(self.path)) as db:
            return dict(self._policy(db))

    @staticmethod
    def _policy(db):
        return db.execute("SELECT epoch, mode, resource FROM policy WHERE id = 1").fetchone()

    def change(self, operation):
        if operation not in {"pause", "resume", "revoke", "terminate", "normal", "low", "critical"}:
            raise ValueError("未知控制操作")
        with closing(database(self.path)) as db, transaction(db):
            current = self._policy(db)
            mode, resource = current["mode"], current["resource"]
            if mode == "terminated":
                if operation != "terminate":
                    raise Denied("宿主已永久终止")
                return dict(current)
            if operation in {"pause", "revoke", "terminate"}:
                mode = "terminated" if operation == "terminate" else "paused"
            elif operation == "resume":
                if resource == "critical":
                    raise Denied("硬资源限制尚未解除")
                mode = "active"
            else:
                resource = operation
                if resource == "critical":
                    mode = "paused"
            if (mode, resource) != (current["mode"], current["resource"]) or operation == "revoke":
                epoch = current["epoch"] + 1
                db.execute("UPDATE policy SET epoch=?, mode=?, resource=? WHERE id=1", (epoch, mode, resource))
                db.execute("INSERT INTO policy_log(epoch, operation, at) VALUES (?, ?, ?)", (epoch, operation, time()))
            return dict(self._policy(db))

    @staticmethod
    def _authorize(db, epoch, expires_at, semantic=False):
        current = Control._policy(db)
        if current["mode"] != "active" or current["epoch"] != epoch or time() >= expires_at:
            raise Denied("许可已暂停、过期或代次失效")
        if semantic and current["resource"] != "normal":
            raise Denied("节能档已停用在线语义")

    def sign(self, intent):
        if intent["op"] != "record" or intent["scope"] != "synthetic" or intent["estimated_cost"] != 0:
            raise Denied("S0 只签出零成本的合成动作")
        with closing(database(self.path)) as db, transaction(db):
            self._authorize(db, intent["epoch"], intent["expires_at"])
            if db.execute("SELECT 1 FROM permits WHERE action_id=?", (intent["action_id"],)).fetchone():
                raise Denied("该动作已经签出")
            if db.execute("SELECT 1 FROM effects WHERE subject=? AND revision=?",
                          (intent["object_ref"], intent["expected_rev"])).fetchone():
                raise Denied("这个对象版本已产生效果")
            db.execute(
                "INSERT INTO permits VALUES (?, ?, ?, ?, 'signed')",
                (intent["action_id"], intent["epoch"], intent["expires_at"], encode(intent)),
            )

    def perform(self, intent):
        """Consume the permit and record the virtual effect in the same transaction."""
        with closing(database(self.path)) as db, transaction(db):
            self._authorize(db, intent["epoch"], intent["expires_at"])
            permit = db.execute("SELECT payload, status FROM permits WHERE action_id=?", (intent["action_id"],)).fetchone()
            if not permit or permit["status"] != "signed" or permit["payload"] != encode(intent):
                raise Denied("缺少与当前动作一致的单次许可")
            db.execute(
                """INSERT INTO virtual_files VALUES (?, ?, ?)
                   ON CONFLICT(subject) DO UPDATE SET revision=excluded.revision, content=excluded.content""",
                (intent["object_ref"], intent["expected_rev"], intent["value"]),
            )
            db.execute(
                "INSERT INTO effects(action_id, subject, revision, at) VALUES (?, ?, ?, ?)",
                (intent["action_id"], intent["object_ref"], intent["expected_rev"], time()),
            )
            db.execute("UPDATE permits SET status='applied' WHERE action_id=?", (intent["action_id"],))

    def abandon_intent(self, action_id):
        with closing(database(self.path)) as db:
            db.execute("UPDATE permits SET status='abandoned' WHERE action_id=? AND status='signed'", (action_id,))

    def reconcile(self, after, abandon=False):
        with closing(database(self.path)) as db, transaction(db):
            if abandon:
                # This world and its permit ledger commit atomically. A signed permit
                # without an effect is provably unexecuted.
                db.execute("UPDATE permits SET status='abandoned' WHERE status='signed'")
                db.execute("UPDATE consultations SET status='interrupted' WHERE status='reserved'")
            return [dict(row) for row in db.execute("SELECT * FROM effects WHERE ordinal>? ORDER BY ordinal", (after,))]

    def reserve_consultation(self, ticket, boot, limit):
        with closing(database(self.path)) as db, transaction(db):
            self._authorize(db, ticket["epoch"], ticket["expires_at"], semantic=True)
            count = db.execute("SELECT count(*) FROM consultations WHERE boot=?", (boot,)).fetchone()[0]
            if count >= limit:
                raise Denied("本次宿主的 ChatGPT 咨询额度已用完")
            db.execute("INSERT INTO consultations VALUES (?, ?, ?, 'reserved', ?)",
                       (ticket["id"], boot, ticket["epoch"], time()))

    def allow_consultation(self, ticket):
        with closing(database(self.path)) as db:
            self._authorize(db, ticket["epoch"], ticket["expires_at"], semantic=True)

    def finish_consultation(self, ticket_id, status, expires_at=None):
        with closing(database(self.path)) as db, transaction(db):
            row = db.execute("SELECT epoch, status FROM consultations WHERE ticket=?", (ticket_id,)).fetchone()
            if status == "received":
                try:
                    if row is None or row["status"] != "reserved":
                        raise Denied("咨询许可已失效")
                    self._authorize(db, row["epoch"], expires_at, semantic=True)
                except Denied:
                    status = "stale"
            db.execute("UPDATE consultations SET status=? WHERE ticket=? AND status='reserved'", (status, ticket_id))
            return status
