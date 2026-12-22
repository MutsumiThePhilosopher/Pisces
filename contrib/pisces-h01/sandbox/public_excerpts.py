"""A bounded, non-networked excerpt checker for the original source directory.

Input is one canonical request per line. Only single-byte outcomes leave the
child. File names, matched fragments and documents never return to the operator.
"""

import codecs
import os
import re
import stat
import sys
import unicodedata
from pathlib import Path
from urllib.parse import unquote_plus
from xml.etree import ElementTree
from zipfile import ZipFile

FOLDER = Path("/sources")
MAX_TOTAL = 256 * 1024**2
MAX_XML = 32 * 1024**2
CHUNK = 65536
MARK = re.compile(r"[\W_]+")
CJK = re.compile(r"[\u3400-\u9fff]")
SPLIT = re.compile(r"[\s_./?&=]+")


# arXiv switched from four to five sequence digits in January 2015.
# This exception is for one canonical abstract path, never a search term,
# arbitrary numeric path, host suffix, redirect target or query parameter.
ABSTRACT = re.compile(
    r"https://arxiv[.]org/abs/(?P<date>[0-9]{2}(?:0[1-9]|1[012]))"
    r"[.](?P<number>[0-9]{4,5})(?:v[1-9][0-9]{0,2})?"
)


def abstract_number(url):
    match = ABSTRACT.fullmatch(url)
    if not match:
        return None
    date, number = match.groups()
    if date < "0704" or len(number) != (4 if date < "1501" else 5) or not int(number):
        return None
    return date + number


def fingerprint(text):
    return MARK.sub("", unicodedata.normalize("NFKC", text).casefold())


def excerpts(req):
    """Check complete spans, overlapping windows and both ends, also on decoded URLs."""
    search = req["op"] == "search"
    text = req["query"] if search else unquote_plus(req["url"].removeprefix("https://"))
    parts = (text,) if search else (text, *SPLIT.split(text))
    spans = set()
    if not search:
        # A paper number that also occurs in the private material must
        # remain local even though it is shorter than the usual window.
        number = abstract_number(req["url"])
        if number is not None:
            spans.add(number)
    for part in parts:
        normal = fingerprint(part)
        width = 7 if CJK.search(normal) else 18
        if len(normal) < width:
            continue
        spans.update(
            normal[i : i + width]
            for i in range(0, len(normal) - width + 1, max(1, width // 2))
        )
        spans.add(normal[-width:])
    return tuple(s.encode() for s in spans)


def stream(file, encoding):
    decoder = codecs.getincrementaldecoder(encoding)(errors="strict")
    while data := file.read(CHUNK):
        yield decoder.decode(data)
    yield decoder.decode(b"", final=True)


def sheets(file):
    """Never execute macros/formulas, unpack paths or follow relationships."""
    with ZipFile(file) as archive:
        members = archive.infolist()
        if len(members) > 2048 or sum(item.file_size for item in members) > MAX_XML:
            raise ValueError("source_size")
        found = False
        for item in members:
            if not item.filename.casefold().endswith(".xml"):
                continue
            raw = archive.read(item)
            if (
                b"<!DOCTYPE" in raw.upper()
                or b"<!ENTITY" in raw.upper()
                or b"\x00" in raw
            ):
                raise ValueError("source_xml")
            root = ElementTree.fromstring(raw)
            if item.filename.startswith("xl/worksheets/"):
                found = True
            yield "".join(root.itertext())
        if not found:
            raise ValueError("source_sheet")


def add(target, blocks):
    for text in blocks:
        for i in range(0, len(text), CHUNK):
            target.extend(fingerprint(text[i : i + CHUNK]).encode())


def load(folder):
    rows = sorted(folder.iterdir())
    if not 1 <= len(rows) <= 32:
        raise ValueError("source_count")
    out = bytearray()
    total = 0
    for path in rows:
        st = path.lstat()
        total += st.st_size
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or total > MAX_TOTAL:
            raise ValueError("source_metadata")
        add(out, [path.name])
        with os.fdopen(
            os.open(path, os.O_NOFOLLOW | os.O_NONBLOCK | os.O_RDONLY), "rb"
        ) as f:
            if not os.path.samestat(st, os.fstat(f.fileno())):
                raise ValueError("source_change")
            if path.suffix.casefold() == ".xlsx":
                add(out, sheets(f))
            elif path.suffix.casefold() in (".csv", ".txt", ".md", ".json", ".jsonl"):
                start = len(out)
                try:
                    add(out, stream(f, "utf-8-sig"))
                except UnicodeDecodeError:
                    del out[start:]
                    f.seek(0)
                    add(out, stream(f, "gb18030"))
            else:
                raise ValueError("source_type")
        if len(out) > MAX_TOTAL * 2:
            raise ValueError("source_bytes")
    if not out:
        raise ValueError("source_empty")
    return out


def main():
    import json
    import socket

    if (
        os.getuid() != 65534
        or os.getgid() != 65534
        or os.getgroups()
        or socket.gethostname() != "excerpt-check"
        or Path("/proc").exists()
        or not os.statvfs(FOLDER).f_flag & os.ST_RDONLY
        or {name for _, name in socket.if_nameindex()} - {"lo"}
    ):
        return 2
    index = load(FOLDER)
    os.write(1, b"R")
    while data := sys.stdin.buffer.readline(2049):
        if len(data) > 2048 or not data.endswith(b"\n"):
            return 2
        spans = excerpts(json.loads(data))
        clear = not any(span in index for span in spans)
        os.write(1, b"Y" if clear else b"N")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001 - do not leak private parser diagnostics
        sys.exit(2)
