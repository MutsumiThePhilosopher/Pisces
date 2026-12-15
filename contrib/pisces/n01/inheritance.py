"""Adopt the sealed resident prefix in place. There is still one Session.

No imported prompt is executed. Both its control origin and the original
sensor clock remain available. The Headlong writer records the switchover
once, then appends to the recovered owner. All former files stay immutable.
"""
from hashlib import sha256
import json
from pathlib import Path

from . import intent,private_stream
from .conjecture import digest


VERSION = "history-boundary/1"


def checksum(path):
    with path.open("rb") as stream:
        h = sha256()
        for block in iter(lambda:stream.read(65536),b""):
            h.update(block)
        return h.hexdigest()


def recover(db,net,revision,readonly):
    row = db.execute("SELECT body FROM audit WHERE kind='inherited'").fetchall()
    filename = db.execute("PRAGMA database_list").fetchone()[2]
    if not filename:
        return None,None
    parent = Path(filename).parent
    tape = parent/"history.bin"
    index = parent/"index.jsonl"
    if not row and not (tape.exists() or index.exists()):
        return None,None
    if len(row)>1 or (not row and (readonly or db.execute(
            "SELECT 1 FROM audit WHERE kind='neural' LIMIT 1").fetchone())):
        raise ValueError("an unbound prefix cannot silently replace an existing owner")
    if any(p.is_symlink() or not p.is_file() or p.stat().st_mode&0o077 for p in (tape,index)):
        raise PermissionError("keep the two original private history files in place")
    current = intent.read_index(parent)
    expected = current[-1]["status"]
    if revision!=expected["state"]["revision"]:
        raise ValueError("incompatible old neural state")
    reference = private_stream.Tape(tape)
    session,proof = private_stream.playback(net,revision,reference)
    if proof["replayed_effects"] or session.status()!=expected["state"] or (
            reference.parent!=expected["head"] or reference.pairs!=expected["pairs"]):
        raise ValueError("incomplete experience or unindexed remainder")
    details = dict(version=VERSION,authority="resident-passive",head=reference.parent,
                   pairs=reference.pairs,events=session.owner.history.version,
                   final_state=expected["state"]["state"],weight=revision,
                   previous_observations=len(current),final_time=current[-1]["utc"],
                   attached_index=checksum(index),attached_history=checksum(tape),
                   marker=proof["snapshot"],pending=expected["state"]["ticket"])
    if row:
        if json.loads(row[0][0])!=details:
            raise ValueError("different pre-migration identity")
    else:
        with db:
            db.execute("INSERT INTO audit(kind,body) VALUES ('inherited',?)",
                       (json.dumps(details,sort_keys=True,separators=(",",":")),))
    return session,details


def join(log):
    if not log.base or log.history.read("handover:prior"):
        return
    from .trajectory import stamp,transaction
    with log.db:
        transaction(log.db)
        now = stamp()
        prior = log.base
        refs = []
        if prior["pending"]:
            log.invoke("end-observation",prior["pending"],"gap:paused-camera",now,
                       exhibit=dict(id="gap:paused-camera",source=VERSION,unknown=True))
            refs.append("gap:paused-camera")
        log.record("handover:prior",VERSION,dict(earlier=digest(prior),at=now,
                   prior=prior["authority"],next="headlong-n02",receipt="unknown" if refs else None,
                   old_observations=prior["previous_observations"],previous_time=prior["final_time"],
                   old_model=prior["weight"],continuity=prior["final_state"]),refs,at=now)
