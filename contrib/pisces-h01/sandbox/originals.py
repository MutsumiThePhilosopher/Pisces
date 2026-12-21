"""Optional, identity-bound read-only sources. Never mount the operator directory.

The operator feeds a bounded JSON line followed by counted file bytes. There
is no archive extraction, shell, path argument, web fetch or model-facing
installer. All import validation and pinning precedes the sandboxed worker.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import stat
import tempfile

from pisces_h01.codec import canonical, fields, hashed, number, parse, public_data, require
from pisces_h01.config import private, write_private
from pisces_h01.continuity.journal import digest
from .vault import sync_dir

SCHEMA = "pisces.private-sources/1"
MAX_HEADER = 16384
SIZE = 256 * 1024**2
NAME = re.compile(r"[\w][\w .()（）-]{0,118}\.(?:csv|xlsx|txt|md|jsonl?)")


@dataclass(frozen=True)
class Collection:
    directory: Path
    index: dict
    stamp: str


def catalogue(obj):
    fields(obj, ("schema", "files"))
    rows = obj["files"]
    require(obj["schema"] == SCHEMA and type(rows) is list and 1 <= len(rows) <= 32,
            "source_catalogue")
    names = set()
    total = 0
    for row in rows:
        fields(row, ("name", "bytes", "sha256", "description"))
        n, d = row["name"], row["description"]
        require(type(n) is str and NAME.fullmatch(n) and len(n.encode()) <= 192
                and n.casefold() not in names and type(d) is str and d.isprintable()
                and 0 < len(d.encode()) <= 320, "source_name")
        names.add(n.casefold())
        total += number(row["bytes"], 1, SIZE, integer=True)
        digest(row["sha256"])
    require(total <= SIZE and len(canonical(obj).encode()) < MAX_HEADER, "source_size")
    public_data(obj)
    return obj


def key(guard, obj):
    return hashed(dict(identity=hashed(guard), index=catalogue(obj)))


def location(base):
    require(base.is_absolute() and base.resolve(strict=True) == base, "source_location")
    return private(base, True)/"source-books"


def verify(base, guard, stamp):
    folder = private(private(location(base), True)/digest(stamp), True)
    meta = private(folder/"catalogue")
    require(meta.stat().st_size <= MAX_HEADER, "source_header")
    obj = catalogue(parse(meta.read_bytes(), MAX_HEADER))
    require(key(guard, obj) == stamp, "source_identity")
    target = folder/"files"
    st = target.lstat()
    require(stat.S_ISDIR(st.st_mode) and stat.S_IMODE(st.st_mode) == 0o555
            and st.st_uid == os.geteuid() and target.resolve(strict=True) == target
            and sorted(os.listdir(target)) == sorted(r["name"] for r in obj["files"]),
            "source_set")
    for item in obj["files"]:
        path = target/item["name"]
        s = path.lstat()
        require(s.st_uid == os.geteuid() and s.st_nlink == 1 and stat.S_ISREG(s.st_mode)
                and stat.S_IMODE(s.st_mode) == 0o444 and s.st_size == item["bytes"]
                and s.st_dev == st.st_dev, "source_mode")
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
            require(os.path.samestat(s, os.fstat(f.fileno())), "source_replaced")
            sha = hashlib.sha256()
            for chunk in iter(lambda: f.read(262144), b""):
                sha.update(chunk)
            require(sha.hexdigest() == item["sha256"], "source_changed")
    return Collection(target, obj, stamp)


def install(base, guard, stream):
    """Operator only. No replacement of an existing set, no activation on import."""
    raw = stream.readline(MAX_HEADER + 1)
    require(raw.endswith(b"\n") and len(raw) <= MAX_HEADER, "source_header")
    obj = catalogue(parse(raw, MAX_HEADER))
    stamp = key(guard, obj)
    root = location(base)
    root.mkdir(mode=0o700, exist_ok=True)
    private(root, True)
    target = root/stamp
    with tempfile.TemporaryDirectory(dir=root) as scratch:
        temp = Path(scratch)/"collection"
        temp.mkdir(mode=0o700)
        dest = temp/"files"
        dest.mkdir(mode=0o700)
        for item in obj["files"]:
            count = item["bytes"]
            sha = hashlib.sha256()
            path = dest/item["name"]
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as f:
                while count:
                    chunk = stream.read(min(count, 262144))
                    require(chunk and len(chunk) <= count, "source_short")
                    sha.update(chunk)
                    f.write(chunk)
                    count -= len(chunk)
                require(sha.hexdigest() == item["sha256"], "source_changed")
                f.flush()
                os.fchmod(fd, 0o444)
                os.fsync(fd)
        require(not stream.read(1), "source_trailing")
        if not os.path.lexists(target):
            write_private(temp/"catalogue", canonical(obj).encode())
            dest.chmod(0o555)
            sync_dir(dest)
            sync_dir(temp)
            temp.rename(target)
            sync_dir(root)
    return verify(base, guard, stamp)


def for_grant(base, guard, grant, carry):
    if "reading" not in carry:
        return None
    from pisces_h01.continuity.policy import private_sources_allowed
    require(private_sources_allowed(grant)
            and grant.purpose in ("private", "synthetic"), "source_scope")
    if grant.purpose == "private":
        from pisces_h01.codec import uid
        from pisces_h01.continuity.policy import OWL
        parent = private(base/("span-" + uid(carry["span"])), True)
        doc = private(parent/"authority")
        require(doc.stat().st_size <= 65536, "source_authority")
        record = parse(doc.read_bytes(), 65536)
        terms = record["terms"]
        if grant.web_reads:
            from . import period_cadence
            period_cadence.match(terms, grant)
        require(terms["id"] == carry["span"] and terms["guard"] == hashed(guard)
                and record["stamp"] == hashed(terms) == carry["authority"]
                and terms["reading"] == carry["reading"] and terms["owl"] == carry["owl"] == OWL,
                "source_authority")
    return verify(base, guard, carry["reading"])
