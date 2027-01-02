"""SQLite connections and the operating-system lock for the state writer."""

from contextlib import closing, contextmanager
from hashlib import sha256
from importlib.machinery import PathFinder
import json
import os
from pathlib import Path
import sqlite3 as stdlib_sqlite
import sys


def _sqlite_driver():
    runtime = "sqlite-runtime" if os.name == "nt" else "sqlite-runtime-linux"
    local = Path(__file__).resolve().parents[1] / ".pisces" / runtime
    package = local / "pysqlite3"
    if (not (package / "__init__.py").is_file()
            or PathFinder.find_spec("pysqlite3._sqlite3", [str(package)]) is None):
        return stdlib_sqlite
    sys.path.insert(0, str(local))
    try:
        import pysqlite3
    finally:
        sys.path.remove(str(local))
    return pysqlite3


sqlite3 = _sqlite_driver()


def sqlite_runtime():
    with closing(sqlite3.connect(":memory:")) as db:
        version, source_id = db.execute("SELECT sqlite_version(), sqlite_source_id()").fetchone()
    parts = tuple(map(int, version.split(".")))
    fixed = (parts >= (3, 51, 3) or (3, 50, 7) <= parts < (3, 51, 0)
             or (3, 44, 6) <= parts < (3, 45, 0))
    return {"version": version, "source_id": source_id, "wal_reset_fixed": fixed, "driver": sqlite3.__name__}


def backup_database(source, destination):
    if destination.exists():
        raise FileExistsError(destination)
    with closing(database(source)) as original, closing(sqlite3.connect(str(destination))) as copy:
        original.backup(copy, pages=64)
        check = copy.execute("PRAGMA quick_check").fetchone()[0]
        if check != "ok":
            raise RuntimeError(f"SQLite backup quick_check: {check}")


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def database(path):
    connection = sqlite3.connect(str(path), isolation_level=None, timeout=5)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA synchronous=FULL")
        return connection
    except Exception:
        connection.close()
        raise


@contextmanager
def transaction(connection):
    connection.execute("BEGIN IMMEDIATE")
    try:
        yield
        connection.commit()
    except BaseException:
        connection.rollback()
        raise


@contextmanager
def writer_lock(path):
    with path.open("a+b") as stream:
        stream.seek(0, os.SEEK_END)
        if stream.tell() == 0:
            stream.write(b"\0")
            stream.flush()
        stream.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("已有宿主持有写租约") from error
        yield
