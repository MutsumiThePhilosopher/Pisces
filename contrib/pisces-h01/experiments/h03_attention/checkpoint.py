"""Versioned, atomic checkpoint for offline nomination experiments."""
import json
import os
from pathlib import Path
import tempfile

from nominations import Nominations, Proposal
from shadow import encode


def export(book):
    # Producer configuration and versioned proposals only. Current source heads
    # must be supplied anew by the owner after recovery.
    return dict(schema=1, producers=dict(book._lanes),
        states={producer:[rev,[[name,[[root,v,json.loads(body)] for root,v,body in claims],
                                    priority,parent] for name,claims,priority,parent in values]]
                for producer,(rev,values) in sorted(book._state.items())},
        elections={str(k):v for k,v in sorted(book._elections.items())})


def restore(path, registry):
    data=json.loads(Path(path).read_bytes())
    if (set(data)!={"schema","producers","states","elections"} or type(data["schema"]) is not int
            or data["schema"]!=1 or data["producers"]!=registry):
        raise ValueError("incompatible checkpoint")
    book=Nominations(registry)
    for producer,(revision,props) in data["states"].items():
        book.update(producer,revision,tuple(Proposal(i,tuple(tuple(x) for x in claims),priority,parent)
                                           for i,claims,priority,parent in props))
    for k,digest in data["elections"].items():
        if (not k.isdecimal() or str(int(k))!=k or int(k)<1 or type(digest) is not str
                or len(digest)!=64 or any(c not in "0123456789abcdef" for c in digest)):
            raise ValueError("invalid checkpoint election")
        book._elections[int(k)]=digest
    return book


def save(path, book, *, before_replace=None):
    """Publish a detached snapshot atomically. One trusted synthetic writer."""
    path=Path(path)
    candidate=encode(export(book))
    old=path.read_bytes() if path.exists() else None
    if candidate==old:
        return False
    if old is not None:
        previous=json.loads(old)
        current=json.loads(candidate)
        if previous["schema"]!=current["schema"] or previous["producers"]!=current["producers"]:
            raise ValueError("checkpoint scope changed")
        for producer,(revision,body) in previous["states"].items():
            state=current["states"].get(producer)
            if not state or revision>state[0] or (revision==state[0] and body!=state[1]):
                raise ValueError("producer checkpoint regressed")
        if any(current["elections"].get(k)!=v for k,v in previous["elections"].items()):
            raise ValueError("election checkpoint regressed")
    fd,name=tempfile.mkstemp(prefix=".nomination-",dir=path.parent)
    try:
        with os.fdopen(fd,"wb") as f:
            f.write(candidate)
            f.flush()
            os.fsync(f.fileno())
        if before_replace:
            before_replace()
        os.replace(name,path)
        directory=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        Path(name).unlink(missing_ok=True)
    return True
