"""Local preparation of previously reviewed Care and archive records."""
import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import sys
from tempfile import NamedTemporaryFile

from ..codec import Rejected, canonical, require
from .personal_migration import Archive, HistoricalClaim, MAX_BYTES, MAX_RECORDS, SCHEMA

REVIEWED_SCHEMA = "pisces.personal.reviewed-export/1"
COLUMNS = {"source", "handle", "origin", "revision", "replaces", "topic", "field", "kind",
           "occurred_at", "reviewed_at", "valid_until", "confidence", "value"}
ENVELOPE = {"schema", "identity", "subject", "scope", "as_of", "entries"}
EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
LONG_TERM = frozenset(("biography", "preference"))
OPEN_ITEMS = frozenset(("commitment", "goal", "issue", "need"))
ZONED = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
                   r"(?:\.[0-9]{1,3})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])")


def milliseconds(value):
    """Accept actual UTC or a declared offset with millisecond precision."""
    require(type(value) is str and ZONED.fullmatch(value) and not value.endswith("-00:00"),
            "intake_time")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    require(parsed.utcoffset() is not None and parsed.microsecond % 1000 == 0, "intake_time")
    delta = parsed - EPOCH
    return delta.days * 86_400_000 + delta.seconds * 1000 + delta.microseconds // 1000


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "intake_duplicate_key")
        result[key] = value
    return result


def prepare(raw, expected_sha256):
    """Compile a pinned reviewed envelope. This never creates source authority."""
    require(type(raw) is bytes and 0 < len(raw) <= MAX_BYTES, "intake_size")
    require(sha256(raw).hexdigest() == expected_sha256, "intake_digest")
    try:
        data = json.loads(raw.decode("utf-8"), object_pairs_hook=unique)
        require(type(data) is dict and set(data) == ENVELOPE
                and data["schema"] == REVIEWED_SCHEMA, "intake_schema")
        entries = data["entries"]
        require(type(entries) is list and len(entries) <= MAX_RECORDS, "intake_entries")
        records = []
        as_of = milliseconds(data["as_of"])
        for entry in entries:
            require(type(entry) is dict and set(entry) == COLUMNS, "intake_columns")
            row = dict(entry)
            row["occurred"] = milliseconds(row.pop("occurred_at"))
            row["available_at"] = milliseconds(row.pop("reviewed_at"))
            if row["valid_until"] is not None:
                row["valid_until"] = milliseconds(row["valid_until"])
            records.append(HistoricalClaim(**row))
        # Preserve source order independently of export ordering. Exact duplicate
        # revisions, missing links within a supplied chain, and resurrection fail validation.
        records.sort(key=lambda row: (*row.coordinate, row.revision))
        packet = canonical(dict(schema=SCHEMA, identity=data["identity"], subject=data["subject"],
                                scope=data["scope"], as_of=as_of,
                                records=[asdict(row) for row in records])).encode()
        archive = Archive.decode(packet)
        return packet, summarize(archive, as_of)
    except (ValueError, TypeError, KeyError, OverflowError, RecursionError):
        raise Rejected("intake_invalid") from None


def summarize(archive, at):
    counts = Counter()
    expired = 0
    for row in archive.records:
        ended = row.valid_until is not None and at >= row.valid_until
        expired += int(ended)
        if row.kind in ("withdrawn", "unknown", "inference"):
            category = row.kind
        elif ended:
            category = "expired"
        elif row.kind == "expected":
            category = "historical_expectation"
        elif row.field == "phase":
            category = "historical_decision"
        elif row.field in OPEN_ITEMS:
            category = "historically_open"
        elif row.field in LONG_TERM:
            category = "long_term"
        else:
            category = "historical_context"
        counts[category] += 1
    return dict(status="structural_preflight", records=len(archive.records),
                sources=len({row.source for row in archive.records}), categories=dict(counts), expired_heads=expired,
                current_facts=0)


def _read_local(path):
    require(path.is_absolute(), "intake_absolute_path")
    descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(descriptor, "rb") as stream:
        info = os.fstat(stream.fileno())
        require(stat.S_ISREG(info.st_mode) and info.st_size <= MAX_BYTES, "intake_local_file")
        return stream.read(MAX_BYTES + 1)


def _write_private(path, data):
    require(path.is_absolute(), "intake_absolute_path")
    folder = path.parent
    info = folder.lstat()
    require(stat.S_ISDIR(info.st_mode) and info.st_uid == os.geteuid()
            and info.st_mode & 0o077 == 0, "intake_private_directory")
    with NamedTemporaryFile(dir=folder) as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, path, follow_symlinks=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    convert = commands.add_parser("prepare", help="prepare a pinned, already reviewed export")
    convert.add_argument("input", type=Path)
    convert.add_argument("--approved-sha256", required=True)
    convert.add_argument("--out", required=True, type=Path)
    check = commands.add_parser("check", help="classify the heads of a prepared archive")
    check.add_argument("input", type=Path)
    check.add_argument("--at", help="zoned review instant, defaults to packet as_of")
    args = parser.parse_args()
    try:
        raw = _read_local(args.input)
        if args.command == "prepare":
            packet, report = prepare(raw, args.approved_sha256)
            _write_private(args.out, packet)
        else:
            archive = Archive.decode(raw)
            at = milliseconds(args.at) if args.at else archive.as_of
            require(at >= archive.as_of, "intake_cutoff")
            report = summarize(archive, at)
        print(json.dumps(report, sort_keys=True))
    except (OSError, Rejected, ValueError, OverflowError):
        print("personal intake rejected", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
