"""Mount the neural Session on the normal controller's existing transaction log.

The Headlong audit trajectory holds the ordered references, observation
provenance and results. Large private attachments are content-addressed in
the same SQLite transaction. Recovery replays deterministic state changes
only. There is no network, visual capture or tool dispatch on the read path.
"""
from dataclasses import asdict
from hashlib import sha256
import json
import time
import zlib

from .__main__ import Session
from .basis import Record
from .conjecture import canonical,digest


FORMAT = "owner/1"
LIMIT = 2*1024*1024


def unpack(data,limit=LIMIT):
    if len(data)>limit+8192:
        raise ValueError("oversized observation")
    d = zlib.decompressobj()
    raw = d.decompress(data,limit+1)
    if len(raw)>limit or not d.eof or d.unused_data:
        raise ValueError("incomplete observation")
    return raw


def attachment(db,data,*,limit=LIMIT):
    if not db.in_transaction or len(data)>limit:
        raise ValueError("bounded transactional attachment required")
    key = sha256(data).hexdigest()
    db.execute("INSERT OR IGNORE INTO neural_blob VALUES (?,?)",(key,zlib.compress(data,2)))
    return key


def materialize(db,key,*,limit=LIMIT):
    row = db.execute("SELECT data FROM neural_blob WHERE id=?",(key,)).fetchone()
    if row is None:
        raise ValueError("missing sensory attachment")
    raw = unpack(row[0],limit)
    if sha256(raw).hexdigest()!=key:
        raise ValueError("changed sensory attachment")
    return raw


def transaction(db):
    if not db.in_transaction:
        db.execute("BEGIN IMMEDIATE")


def stamp():
    return time.time_ns()//1000


class Journal:
    def __init__(self,ledger,net,revision,semantic,*,readonly=False,on_verified=None,resident=None):
        if on_verified is not None and not readonly:
            raise ValueError("state extraction is available during read-only replay")
        self.ledger = ledger
        self.db = ledger.db
        self.net = net
        self.revision = revision
        self.semantic = semantic
        self.readonly = readonly
        self.resident = resident
        if not readonly:
            self.db.execute("CREATE TABLE IF NOT EXISTS neural_blob(id TEXT PRIMARY KEY,data BLOB NOT NULL)")
            self.db.execute("CREATE INDEX IF NOT EXISTS neural_entries ON audit(seq) WHERE kind='neural'")
        self.restore(on_verified)

    def restore(self,on_verified=None):
        if on_verified is not None and not self.readonly:
            raise ValueError("state extraction is available during read-only replay")
        from . import inheritance
        previous,self.base = inheritance.recover(self.db,self.net,self.revision,self.readonly)
        self.session = previous or Session(self.net,self.revision)
        self.tail = digest(self.base) if self.base else "0"*64
        self.calls = 0
        self.blocks = {}
        self.last_audit = 0
        if self.resident:
            self.resident.reset()
        for seq,body in self.db.execute("SELECT seq,body FROM audit WHERE kind='neural' ORDER BY seq"):
            event = json.loads(body)
            if (event["parent"]!=self.tail or event["i"]!=self.calls or event["format"]!=FORMAT
                    or event["visual"]!=self.revision or event["semantic"]!=self.semantic):
                raise ValueError("incompatible or interrupted neural trajectory")
            call = json.loads(materialize(self.db,event["payload"]))
            self.validate_call(call)
            if call[0]!=event["operation"] or digest(self.session(call))!=event["response"]:
                raise ValueError("neural trajectory does not reproduce")
            if call[0]=="outlook":
                self.session.adaptation.mark(call[1],event["when"])
            self.calls += 1
            self.last_audit = seq
            self.tail = digest(event)
            if self.resident:
                self.resident.consume(self,seq,event,call)
            if on_verified is not None:
                on_verified(self,seq,event,call)
        return self.status()

    def status(self):
        return dict(session=self.session.status(),calls=self.calls,sequence=self.last_audit,
                    tail=self.tail,semantic=self.semantic,format=FORMAT)

    def block(self,key):
        if key not in self.blocks:
            from .assimilation import vision
            from .neural_worker import decode_state
            memory = self.read(key)
            code = decode_state(memory["desc"],materialize(self.db,memory["code"]))
            if code.revision!=self.semantic:
                raise ValueError("incompatible writer")
            self.blocks[key] = dict(uid=key,vector=vision(code.code),seal=code.seal)
            if len(self.blocks)>64:
                self.blocks.pop(next(iter(self.blocks)))
        return self.blocks[key]

    def validate_call(self,call):
        if call[0]=="outlook":
            for value in call[1]["imprints"].values():
                if self.block(value["uid"])!=value:
                    raise ValueError("altered semantic block")

    @property
    def history(self):
        return self.session.owner.history

    def invoke(self,*call,exhibit=None):
        """Must be inside the same write transaction as the controller action."""
        raw = canonical(call).encode()
        link = attachment(self.db,raw)
        operation = call[0]
        self.validate_call(call)
        value = self.session(json.loads(raw))
        event = dict(parent=self.tail,i=self.calls,format=FORMAT,visual=self.revision,
                     semantic=self.semantic,operation=operation,payload=link,
                     response=digest(value),when=stamp())
        if exhibit:
            event["exhibit"] = exhibit
        if operation=="outlook":
            self.session.adaptation.mark(call[1],event["when"])
        self.ledger.audit("neural",**event)
        self.last_audit = self.db.execute("SELECT last_insert_rowid()").fetchone()[0]
        self.tail = digest(event)
        self.calls += 1
        if self.resident:
            self.resident.consume(self,self.last_audit,event,call,live=True)
        return value

    def record(self,uid,source,body,parents=(),*,at=None,kind=None,exhibit=None,cuts=()):
        category = kind or ("derived" if parents else "observation")
        entry = Record(uid,uid,stamp() if at is None else at,("self",),category,canonical(body),
                       cuts=tuple(cuts),based_on=tuple(dict.fromkeys(parents)),speaker=source)
        summary = dict(id=uid,source=source,kind=category,parents=list(entry.based_on))
        if entry.cuts:
            summary["retired"] = [cut.origin for cut in entry.cuts]
        if exhibit:
            summary.update(exhibit)
        self.invoke("intake",asdict(entry),exhibit=summary)
        return uid

    def read(self,uid):
        r = self.history.read(uid)
        if r is None:
            raise ValueError("unknown experience")
        return json.loads(r.content)
