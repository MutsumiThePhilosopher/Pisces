"""Crash-safe records and absolute cutoffs shared by local and cloud runs."""

import hashlib
import json
import os
from pathlib import Path
import time
from uuid import uuid4


def read(path):
    return Path(path).read_text(encoding="utf-8")


def load(path):
    return json.loads(read(path))


def fingerprint(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def lock_config(path, value):
    if path.exists():
        if load(path) != value:
            raise ValueError(f"Run configuration changed. Use a fresh directory for {path}")
    else:
        write(path, value)


class Cutoff:
    def __init__(self, end=None, watch=None):
        self.end = end
        self.watch = watch
        self.refresh = 0.0

    def remaining(self):
        if self.watch and time.monotonic() >= self.refresh:
            from .budget import work_deadline
            limit = work_deadline(self.watch)
            self.end = limit if self.end is None else min(limit, self.end)
            self.refresh = time.monotonic() + 2
        return float("inf") if self.end is None else self.end - time.time()

    def check(self):
        if self.remaining() <= 0:
            raise TimeoutError("Work cutoff reached. Preserve the remaining time for export.")
