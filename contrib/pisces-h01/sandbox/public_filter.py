"""One grant's original-file filter. No network namespace, writable files or secrets."""

from __future__ import annotations

import os
import select
import subprocess
import threading
from pathlib import Path

from pisces_h01.codec import canonical, require

from . import originals, sealed

HERE = Path(__file__).resolve().parent


def command(fd):
    return [
        "/usr/bin/bwrap",
        *sealed.NS,
        "--new-session",
        "--die-with-parent",
        "--hostname",
        "excerpt-check",
        "--perms",
        "0755",
        "--dir",
        "/usr",
        "--ro-bind",
        "/usr/bin",
        "/usr/bin",
        "--ro-bind",
        "/usr/lib",
        "/usr/lib",
        "--ro-bind",
        "/usr/lib64",
        "/usr/lib64",
        "--symlink",
        "usr/lib",
        "/lib",
        "--symlink",
        "usr/lib64",
        "/lib64",
        "--ro-bind",
        str(HERE / "public_excerpts.py"),
        "/check.py",
        "--ro-bind-fd",
        str(fd),
        "/sources",
        "--",
        *sealed.DROP,
        "/usr/bin/prlimit",
        "--core=0",
        "--fsize=0",
        "--as=805306368",
        "--nofile=32",
        "/usr/bin/python3",
        "-ISB",
        "/check.py",
    ]


class Filter:
    """The worker can return only ready, allow or deny. A lost worker cannot approve."""

    def __init__(self, sources):
        require(type(sources) is originals.Collection, "originals_required")
        self.directory = sources.directory
        self.stamp = sources.stamp
        self.process = None
        self.lock = threading.Lock()

    def __enter__(self):
        require(os.geteuid() == 0 and self.process is None, "operator_host")
        try:
            self.start()
        except (OSError, ValueError, subprocess.SubprocessError):
            # Failure of optional public reading closes only this worker.
            self.close()
        return self

    def start(self):
        fd = os.open(self.directory, os.O_PATH | os.O_NOFOLLOW | os.O_DIRECTORY)
        try:
            self.process = subprocess.Popen(
                command(fd),
                pass_fds=(fd,),
                bufsize=0,
                env=sealed.BASE_ENV,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        finally:
            os.close(fd)
        try:
            require(self.read(55) == b"R", "excerpt_start")
        except BaseException:
            self.close()
            raise

    def read(self, timeout):
        stream = self.process.stdout
        if not select.select([stream], [], [], timeout)[0]:
            return b""
        return os.read(stream.fileno(), 1)

    def clear(self, req):
        data = canonical(req).encode() + b"\n"
        with self.lock:
            if self.process is None or len(data) > 2048:
                return False
            try:
                if self.process.stdin.write(data) == len(data):
                    result = self.read(2.0)
                    if result in (b"Y", b"N"):
                        return result == b"Y"
            except (ValueError, OSError):
                pass
            # An incomplete exchange can never bind a later reply to another query.
            self.close()
            return False

    def close(self):
        if self.process is not None:
            p, self.process = self.process, None
            p.stdin.close()
            try:
                p.wait(timeout=2)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait(timeout=3)
            finally:
                p.stdout.close()

    def __exit__(self, *args):
        with self.lock:
            self.close()
