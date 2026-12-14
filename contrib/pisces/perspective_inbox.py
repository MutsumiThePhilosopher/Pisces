"""A local coordinator's bounded view across interrupted evidence batches."""

from contextlib import closing
from copy import deepcopy
import json
import secrets
import sqlite3

from perspective import includes, propose, reports


def visible(row, viewer, people, plan, version):
    """Reduce verified fixture envelopes to the fields this viewer needs."""
    if not isinstance(row, dict) or row.get("verified") is not True or row.get("plan") != plan:
        return None
    if not includes(row.get("audience"), viewer):
        return None
    who, kind, seq = (row.get(k) for k in ("subject", "kind", "sequence"))
    if who not in people or kind not in ("seen", "choice", "delivery"):
        return None
    author = "courier" if kind == "delivery" else who
    if row.get("author") != author or type(seq) is not int or not 0 <= seq < 2**63:
        return None
    data = row.get("data")
    if not isinstance(data, dict) or type(data.get("version")) is not int or data["version"] != version:
        return None
    if kind == "seen":
        value = data.get("ready")
        if type(value) is not bool:
            return None
    elif kind == "choice":
        value = data.get("answer")
        if value not in ("accept", "withdraw", "decline"):
            return None
    else:
        value = None
    return who, kind, seq, json.dumps(value)


def reconnect(path, frame, batch, *, resync=False):
    """Publish a proposal only after a complete merge. Caller supplies current trusted plan and permissions."""
    # Iteration can yield control to callers editing the conversation in place.
    # Keep evidence scoped to the original viewer, roster and plan throughout.
    scope = deepcopy({k: frame[k] for k in ("viewer", "participants", "plan", "permissions")})
    viewer, people = scope["viewer"], scope["participants"]
    plan, version = scope["plan"]["id"], scope["plan"]["version"]
    if (not isinstance(people, (list,tuple)) or len(people) != 2
            or not all(type(x) is str and x for x in [viewer,plan,*people])
            or len(set(people)) != 2 or type(version) is not int or not 0 < version < 2**63):
        raise ValueError("invalid plan scope")
    roster = json.dumps(sorted(people))
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("""CREATE TABLE IF NOT EXISTS plans(
            viewer TEXT, plan TEXT, version INTEGER, roster TEXT, PRIMARY KEY(viewer,plan))""")
        db.execute("""CREATE TABLE IF NOT EXISTS evidence(
            viewer TEXT, plan TEXT, who TEXT, kind TEXT, seq INTEGER, value TEXT,
            PRIMARY KEY(viewer,plan,who,kind,value))""")
        current = db.execute("SELECT version,roster FROM plans WHERE viewer=? AND plan=?", (viewer,plan)).fetchone()
        if current and (current[0] > version or current[0] == version and current[1] != roster):
            return {"action":"hold"}
        # Persist uncertainty before touching the stream. A crash must not expose
        # the old agreement as current while a withdrawal may be in transit.
        db.execute("""CREATE TABLE IF NOT EXISTS incomplete(
            viewer TEXT, plan TEXT, ticket TEXT, PRIMARY KEY(viewer,plan))""")
        scope_key = viewer, plan
        busy = "SELECT ticket FROM incomplete WHERE viewer=? AND plan=?"
        if db.execute(busy, scope_key).fetchone() and resync is not True:
            return {"action":"hold"}
        if not current or current[0] < version:
            db.execute("DELETE FROM evidence WHERE viewer=? AND plan=?", (viewer,plan))
            db.execute("INSERT OR REPLACE INTO plans VALUES (?,?,?,?)", (viewer,plan,version,roster))
        ticket = secrets.token_hex(16)
        db.execute("INSERT OR REPLACE INTO incomplete VALUES (?,?,?)", (*scope_key, ticket))
        db.commit()
        # Keep the marker visible until publication. A yielded withdrawal must
        # survive even if the next read kills this process. Never wait for
        # input with a write lock, and recheck ownership on every write.
        def owns_merge():
            db.execute("BEGIN IMMEDIATE")
            return db.execute(busy, scope_key).fetchone() == (ticket,)

        covered = set()
        for row in batch:
            update = visible(row, viewer, people, plan, version)
            if update is None:
                continue
            who, kind, seq, value = update
            if not owns_merge():
                return {"action":"hold"}
            field_key = viewer, plan, who, kind
            where = "viewer=? AND plan=? AND who=? AND kind=?"
            previous = db.execute("SELECT max(seq) FROM evidence WHERE "+where, field_key).fetchone()[0]
            if previous is not None and previous > seq:
                db.commit()
                continue
            covered.add((who, kind))
            if previous is not None and previous < seq:
                db.execute("DELETE FROM evidence WHERE "+where, field_key)
            # Keep every distinct value at a tied revision, including withdrawals.
            db.execute("INSERT OR IGNORE INTO evidence VALUES (?,?,?,?,?,?)", (*field_key,seq,value))
            db.commit()
        if not owns_merge():
            return {"action":"hold"}
        # A refresh must itself show both parties' current reports and
        # choices. Retained rows and courier receipts cannot fill omissions.
        if resync is True and any((who, kind) not in covered
                                  for who in people for kind in ("seen", "choice")):
            return {"action":"hold"}
        db.execute("DELETE FROM incomplete WHERE viewer=? AND plan=?", scope_key)
        history = []
        for who, kind, seq, value in db.execute(
                "SELECT who,kind,seq,value FROM evidence WHERE viewer=? AND plan=?", (viewer,plan)):
            data = dict(version=version)
            if kind != "delivery":
                data["ready" if kind=="seen" else "answer"] = json.loads(value)
            history.append(dict(kind=kind, subject=who, sequence=seq, plan=plan, data=data,
                                audience=[viewer], verified=True, author="courier" if kind=="delivery" else who))
        # A complete old batch stays useful in its own scope. A new scope or
        # grant requires a fresh request. Compare JSON to distinguish 1 and true.
        current_frame = {k: frame.get(k) for k in scope}
        if json.dumps(scope, sort_keys=True) != json.dumps(current_frame, sort_keys=True):
            return {"action":"hold"}
        packet = dict(scope, strategy="tracked", history=history)
        return propose(packet, reports(packet))
