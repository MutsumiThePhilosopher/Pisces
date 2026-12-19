"""Trusted resource choices. A policy is a ceiling, never an authorization."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import os
from pathlib import Path

from .codec import fields, number, one, parse, require
from .config import private

PATH = Path("/etc/pisces-h01/cognition.json")
EFFORTS = ("high", "max")


@dataclass(frozen=True)
class Limits:
    ordinary_effort: str = "high"
    autonomous_effort: str = "max"
    max_output: int = 2048
    ordinary_blocks: int = 3
    shared_requests: int = 180
    shared_seconds: int = 10800
    shared_rounds: int = 36
    rest_seconds: int = 300

    def __post_init__(self):
        for effort in (self.ordinary_effort, self.autonomous_effort):
            one(effort, EFFORTS, "effort")
        for value, lo, hi in ((self.max_output, 1, 2048), (self.ordinary_blocks, 1, 3),
                              (self.shared_requests, 1, 180), (self.shared_seconds, 200, 10800),
                              (self.shared_rounds, 1, 36), (self.rest_seconds, 300, 10800)):
            number(value, lo, hi, integer=True)

    def effort(self, reflective):
        require(type(reflective) is bool, "effort_mode")
        return self.autonomous_effort if reflective else self.ordinary_effort

    def narrow(self, **choices):
        """Pure entry point for a future allocator. No I/O or increase of the grant."""
        new = replace(self, **fields(choices, (), asdict(self)))
        for k in choices:
            a, b = getattr(self, k), getattr(new, k)
            if k.endswith("_effort"):
                a, b = EFFORTS.index(a), EFFORTS.index(b)
            require(b >= a if k == "rest_seconds" else b <= a, "ceiling")
        return new


def read(raw):
    return Limits(**fields(parse(raw, 2048), (), asdict(Limits())))


def operator():
    """Read only from the operator process. No access from HOME, env or a proposal."""
    if os.geteuid() or not os.path.lexists(PATH):
        return Limits()
    for parent in PATH.parents:
        st = parent.lstat()
        require(parent.resolve(strict=True) == parent and not st.st_uid and not st.st_mode & 0o022,
                "limits_location")
    require(private(PATH).stat().st_size <= 2048, "limits_size")
    return read(PATH.read_bytes())
