"""Private online journal for the ordinary Session. No dispatch during replay.

Keep full events in a protected local stream. No real event is included in
fixtures, public traces or training data. A journal supports auditing, not
a claim that a model retained the same content in its hidden state.
"""
from dataclasses import asdict
from hashlib import sha256
import base64
import json
import os
from pathlib import Path
import zlib

from .__main__ import Session,playback
from .basis import Record
from .conjecture import canonical


def pack(value):
    data = canonical(value).encode()
    if len(data)>100000:
        raise ValueError("bounded event required")
    return base64.b64encode(zlib.compress(data,3)).decode()


def unpack(data,bound):
    raw = base64.b64decode(data,validate=True)
    dec = zlib.decompressobj()
    value = dec.decompress(raw,bound+1)
    if not dec.eof or len(value)>bound or dec.unused_data:
        raise ValueError("unsupported compressed event")
    return value


class Tape:
    def __init__(self,path,head=None):
        self.path = Path(path)
        self.head = head
        self.parent = "0"*64
        self.pairs = 0

    def scan(self):
        self.parent = "0"*64
        self.pairs = 0
        if self.path.is_symlink() or self.path.stat().st_mode & 0o077:
            raise ValueError("private file required")
        with self.path.open("rb") as file:
            while self.head!=self.parent:
                raw = file.readline(300000)
                if not raw:
                    break
                if not raw.endswith(b"\n"):
                    raise ValueError("incomplete journal record")
                previous,index,body = json.loads(raw)
                if previous!=self.parent or index!=self.pairs:
                    raise ValueError("broken journal continuity")
                request,response = json.loads(unpack(body,100000))
                self.parent = sha256(raw).hexdigest()
                self.pairs += 1
                yield "input",request
                yield "output",response
        if self.head is not None and self.parent!=self.head:
            raise ValueError("missing journal anchor")


class Resident:
    """A single process owns the experience history. No execution callbacks in the model."""
    def __init__(self,where,model,revision):
        self.file = Path(where)
        if self.file.parent.stat().st_mode & 0o077:
            raise ValueError("use a private directory")
        self.session = Session(model,revision)
        self.master = self.file.open("xb")
        os.fchmod(self.master.fileno(),0o600)
        self.head = "0"*64
        self.pairs = 0

    def close(self):
        self.master.close()

    def call(self,*parts):
        # Re-materialize the wire format. Mutable UI buffers must never enter a sealed input.
        request = json.loads(canonical(list(parts)))
        result = self.session(request)
        row = (canonical([self.head,self.pairs,pack((request,result))])+"\n").encode()
        self.master.write(row)
        self.master.flush()
        self.head = sha256(row).hexdigest()
        self.pairs += 1
        return result

    def record(self,uid,utc,kind,source,data,parents=()):
        entry = Record(uid,uid,round(utc*1000000),("self",),kind,canonical(data),
                       based_on=tuple(parents),speaker=source)
        self.call("evidence",asdict(entry))
        return entry

    def sync(self):
        self.master.flush()
        os.fsync(self.master.fileno())
        return dict(head=self.head,pairs=self.pairs,state=self.session.status())

    def verify(self):
        expected = self.sync()
        return verify(self.file,self.session.owner.net,expected)


def verify(path,model,expect):
    reference = Tape(path,expect["head"])
    current,proof = playback(model,expect["state"]["revision"],reference)
    if current.status()!=expect["state"] or reference.pairs!=expect["pairs"] or proof["replayed_effects"]:
        raise ValueError("diverging state")
    return proof
