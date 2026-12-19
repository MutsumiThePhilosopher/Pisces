"""Slot-bound presentation settings. No writes to existing identity checkpoints."""
from __future__ import annotations

import os
import secrets
from pisces_h01 import library
from pisces_h01.codec import fields, parse, require, canonical
from pisces_h01.config import private, write_private
from . import vault


def draft_metadata(base):
    path = base/"checkpoints/v1/ids/pisces/library/1.json"
    require(path == path.resolve(strict=True) and path.lstat().st_uid == (os.geteuid() or 65534),
            "private_library")
    first = parse(library.checked(path, 4096))
    library.validate_meta(first)
    require(first["first"], "private_library")
    return first["draft"]


def validate(base, data):
    fields(data, ("sha256", "card"))
    draft = draft_metadata(base)
    require(data["sha256"] == draft["sha256"], "different_draft")
    library.book_card(data["card"], draft)
    return data


def options_for(slot):
    """Called by the trusted controller inside the existing slot lock."""
    base, info = vault.layout(slot)
    path = base/"book-card.json"
    if not os.path.lexists(path):
        return {}
    doc = fields(parse(private(path).read_bytes(), 2048), ("instance", "book"))
    require(doc["instance"] == info["instance"], "different_instance")
    return dict(book=validate(base, doc["book"]))


def configure(slot, op, data=None):
    with vault.locked(slot, None) as (base, info):
        path = base/"book-card.json"
        require(not (base/"incomplete").exists(), "inspect_interruption")
        draft = draft_metadata(base)
        if op == "--install":
            book = validate(base, data)
            temp = base/("book-"+secrets.token_hex(12))
            if os.path.lexists(path):
                private(path)
            write_private(temp, canonical(dict(instance=info["instance"], book=book)).encode())
            os.replace(temp, path)
            vault.sync_dir(base)
        elif op == "--clear":
            private(path).unlink()
            vault.sync_dir(base)
        else:
            require(op == "--status", "usage")
        options = options_for(slot)
        return dict(ok=True, assigned=bool(options), pages=draft["pages"], started=False,
                    entrances=len(options["book"]["card"]["starts"]) if options else 0,
                    checkpoints=vault.generation(base/"checkpoints", vault.classic_limit(base)))
