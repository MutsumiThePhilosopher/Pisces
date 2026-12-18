"""No test flag in the CLI. Simulated time is injected only into a Python supervisor."""
from contextlib import contextmanager
import os
from pathlib import Path
import tempfile
import unittest

from native import Native
from pisces_h01.config import Control
from pisces_h01.runtime import session


class Clock:
    def __init__(self):
        self.t = 1_800_000_000_000

    def __call__(self):
        return self.t

    def advance(self, ms):
        self.t += ms
        return self.t


class Case(unittest.TestCase):
    settings = {}

    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.home = Path(d.name)
        self.native = Native(d.name)
        self.addCleanup(self.native.stop)
        self.root = self.native.root
        self.control = Control.create(self.home / "private", self.native.id, self.root,
                                      dict(h01_enabled=True, **self.settings))
        self.clock = Clock()

    @contextmanager
    def open(self, **kw):
        with session(self.control, now=self.clock, **kw) as r:
            r.drain()
            yield r

    def fork(self, slug="branch"):
        child = self.native.call("traj", "fork", "--slug", slug).stdout.strip()
        fork = self.native.rows("fork")[-1]["step_id"]
        return child, fork

    def child_step(self, child, content):
        return self.native.call("traj", "append", child, "--field", "type=observation",
                                "--field", f"content={content}").stdout.strip()
