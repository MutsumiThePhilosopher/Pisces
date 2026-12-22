"""Trusted resource choices. A policy is a ceiling, never an authorization."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import hashlib
import os
from pathlib import Path

from .codec import fields, number, one, parse, require
from .config import private

PATH = Path("/etc/pisces-h01/cognition.json")
EFFORTS = ("high", "max")
ORDINARY_OUTPUT = 2048
SHARED_OUTPUT = 15000
# Only available to an explicit, metered, paired native-history grant.
PAIRED_OUTPUT = 50_000
WORKER_SECONDS = 63
SHARED_SECONDS = 300
SHARED_METER_MS = 390000
WINDOW_SECONDS = 10800
# Leave room for the route and worker to exit and for the isolated HOME
# to be verified and committed before the operator's absolute deadline.
COMMIT_SECONDS = 90


def admission(idle):
    """Don't enter an expensive new request just before stopping."""
    number(idle, 1, SHARED_SECONDS, integer=True)
    return max(150, idle + COMMIT_SECONDS)


def window_deadline(start, seconds):
    """Absolute monotonic deadline, shared by the trusted Linux workers."""
    number(seconds, 130, WINDOW_SECONDS, integer=True)
    return int((start + seconds - COMMIT_SECONDS) * 1000)


def span(deadline, now):
    remaining = number(deadline, 1, integer=True)-int(now*1000)
    return number((remaining+999)//1000, 1, WINDOW_SECONDS, integer=True)


def exit_for(reason):
    if reason in ("window_margin","provider_window_deadline"):
        return "time_margin"
    if reason in ("operator_pause","operator_stop"):
        return reason
    return "incomplete"


# Only the complete, release-pinned shellm system prompt in an operator
# window is eligible. Neither a role hint nor history can opt in.
MONOLITH = "0ca0901513eda0ca1f8e631be1f1bca434e5579876805bdfd2366852962564c9"


def private_shell(system):
    return isinstance(system, str) and hashlib.sha256(system.encode()).hexdigest() == MONOLITH


def worker_timeout(system, shared, turns, seconds):
    require(type(shared) is bool, "scope")
    number(turns, 0, 180 if shared else 3, integer=True)
    elevated = shared and turns and private_shell(system)
    return number(seconds, 1, SHARED_SECONDS if elevated else WORKER_SECONDS, integer=True)


def remaining_timeout(seconds, remaining):
    """Legacy non-streaming diagnostic cutoff. Do not use as a live idle clock."""
    number(seconds, 1, SHARED_SECONDS, integer=True)
    require(remaining > 90, "remaining_budget")
    return min(seconds, max(1, int(remaining) - 90))


def adapter_seconds(seconds):
    # Only the provider's worker alarm is model time. Allow startup and
    # shutdown of the isolated route before the fd and Bash watchdog close.
    number(seconds, 1, SHARED_SECONDS, integer=True)
    return 105 if seconds <= WORKER_SECONDS else seconds + 80


def round_rest(value):
    """Zero is the normal event-driven cadence; retain explicit legacy intervals."""
    number(value,0,10800,integer=True)
    require(value==0 or value>=300,"range")
    return value


@dataclass(frozen=True)
class Limits:
    ordinary_effort: str = "high"
    autonomous_effort: str = "max"
    max_output: int = ORDINARY_OUTPUT
    ordinary_blocks: int = 3
    shared_max_output: int = ORDINARY_OUTPUT
    shared_timeout: int = WORKER_SECONDS
    shared_requests: int = 180
    shared_seconds: int = 10800
    shared_rounds: int = 36
    # Existing operator documents without this field retain their old floor.
    # Paired zero-rest grants are selected by the signed cadence handoff.
    rest_seconds: int = 300

    def __post_init__(self):
        for effort in (self.ordinary_effort, self.autonomous_effort):
            one(effort, EFFORTS, "effort")
        for value, lo, hi in ((self.max_output, 1, ORDINARY_OUTPUT), (self.ordinary_blocks, 1, 3),
                              (self.shared_max_output, 1, SHARED_OUTPUT),
                              (self.shared_timeout, 1, SHARED_SECONDS),
                              (self.shared_requests, 1, 180), (self.shared_seconds, 200, 10800),
                              (self.shared_rounds, 1, 36)):
            number(value, lo, hi, integer=True)
        round_rest(self.rest_seconds)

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


def _operator_defaults(simulated):
    require(type(simulated) is bool, "scope")
    return Limits(rest_seconds=0) if simulated else Limits()


def for_recovery(current, until, raw, *, simulated=False):
    """One explicit foreground invocation. Never override an installed operator policy."""
    require(current == _operator_defaults(simulated) and (os.geteuid() or not os.path.lexists(PATH)),
            "installed_policy")
    data = fields(parse(raw, 512), ("until", "shared_max_output", "shared_timeout"))
    require(number(data.pop("until"), 1, 2**53, integer=True) == until, "wrong_period")
    return replace(current, **data)


def operator(*, simulated=False):
    """Read only from the operator process. No access from HOME, env or a proposal."""
    if os.geteuid() or not os.path.lexists(PATH):
        # A standalone simulation has no live cadence to inherit. Keep the
        # legacy default for real callers and for incomplete operator files.
        return _operator_defaults(simulated)
    for parent in PATH.parents:
        st = parent.lstat()
        require(parent.resolve(strict=True) == parent and not st.st_uid and not st.st_mode & 0o022,
                "limits_location")
    require(private(PATH).stat().st_size <= 2048, "limits_size")
    return read(PATH.read_bytes())
