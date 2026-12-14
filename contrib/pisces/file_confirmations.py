"""Read bounded, scoped confirmation observations from a private local source."""

import hashlib
import json
import os
import stat

from file_workbench import fingerprint

MAX_RECORD_BYTES = 4096


def confirmation_key(subject, expectation, version):
    return fingerprint(["file-confirmation", subject, expectation, version])


def unique_fields(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("duplicate file confirmation field")
    return value


class FileConfirmations:
    def __init__(self, directory):
        self.directory = directory
        directory.mkdir(mode=0o700, exist_ok=True)
        os.close(self.open_directory())

    def open_directory(self):
        handle = os.open(self.directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        meta = os.fstat(handle)
        if meta.st_uid != os.getuid() or meta.st_mode & 0o077:
            os.close(handle)
            raise ValueError("file confirmation directory must be private")
        return handle

    @classmethod
    def open(cls, ledger, state, requested):
        db = ledger.db
        existing = db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='file_confirmation_input'").fetchone()
        if not existing and not requested:
            return None
        source = cls(state / "file-confirmations")
        if not existing:
            with db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("CREATE TABLE file_confirmation_input (singleton INTEGER PRIMARY KEY CHECK(singleton=1))")
                db.execute("INSERT INTO file_confirmation_input VALUES (1)")
                db.execute("""
                    CREATE TRIGGER verify_file_confirmation_receipt BEFORE INSERT ON receipts
                    WHEN json_extract(NEW.body,'$.action')='check'
                     AND json_extract(NEW.body,'$.status')='applied'
                     AND json_extract(NEW.body,'$.evidence.source') IS NOT 'file_confirmation'
                    BEGIN SELECT RAISE(ABORT,'file confirmation evidence is required'); END
                """)
                ledger.audit("file_confirmation_input_enabled", epoch=ledger.epoch)
        elif db.execute("SELECT 1 FROM file_confirmation_input WHERE singleton=1").fetchone() is None:
            raise ValueError("missing file confirmation configuration")
        return source

    def read(self, candidate):
        expected = {"subject": candidate["subject"], "expectation": candidate["expectation"],
                    "version": candidate["dependencies"]["expectation"]["version"]}
        key = confirmation_key(**expected)
        directory = self.open_directory()
        try:
            handle = os.open(f"{key}.json", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
            with os.fdopen(handle, "rb") as source:
                meta = os.fstat(source.fileno())
                if not stat.S_ISREG(meta.st_mode) or meta.st_uid != os.getuid() or meta.st_mode & 0o022:
                    raise ValueError("file confirmation must be a regular, owner-controlled file")
                raw = source.read(MAX_RECORD_BYTES + 1)
        finally:
            os.close(directory)
        if len(raw) > MAX_RECORD_BYTES:
            raise ValueError("file confirmation record is too large")
        value = json.loads(raw, object_pairs_hook=unique_fields)
        if (not isinstance(value, dict) or value.keys() != expected.keys() | {"found"}
                or type(value["version"]) is not int or type(value["found"]) is not bool
                or any(value[name] != field for name, field in expected.items())):
            raise ValueError("file confirmation scope mismatch")
        return value["found"], {"source": "file_confirmation", "key": key, "sha256": hashlib.sha256(raw).hexdigest()}
