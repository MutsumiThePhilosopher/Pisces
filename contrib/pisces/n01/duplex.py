"""A single writer shares a copy of a view, never the action capability.

An interrupt is advisory for compute. Authorization at publication and
execution is authoritative even if cancellation arrived too late.
"""
from dataclasses import dataclass
import math
from threading import Event, get_ident
from time import monotonic

import torch

from .relay import Loop, Result


@dataclass(frozen=True)
class Incoming:
    channel: int
    number: int
    text: str | None  # None is withdrawal of the operation in this workspace.

    def __post_init__(self):
        if (type(self.channel) is not int or self.channel < 0 or
                type(self.number) is not int or not 0 < self.number < 2**63 or
                self.text is not None and (not isinstance(self.text, str) or not self.text)):
            raise ValueError("invalid delivery")


@dataclass(frozen=True)
class Work:
    sequence: int
    channel: int
    version: int
    expires: float
    query: str
    view: torch.Tensor
    halt: Event


@dataclass(frozen=True)
class Proposal:
    result: Result
    forced: int
    revised: torch.Tensor


@dataclass(frozen=True)
class Dispatch:
    accepted: bool
    invalidated: bool
    provisional: Result | None


class Coordinator:
    """One foreground request, any of a bounded set of independent windows."""

    def __init__(self, models, channels=2, clock=monotonic):
        if type(channels) is not int or not 0 < channels <= 16:
            raise ValueError("bounded window set required")
        self.owner = get_ident()
        self.loops = [Loop(models) for _ in range(channels)]
        self.active = [True]*channels
        self.clock = clock
        self.last = clock()
        self.sequence = 0
        self.current = None
        self.attempts = 0

    def _tick(self):
        if get_ident() != self.owner:
            raise RuntimeError("only the owner may write")
        now = self.clock()
        if not math.isfinite(now) or now < self.last:
            raise ValueError("non-monotone clock")
        for loop in self.loops:
            loop.wait(now-self.last)
        self.last = now
        if self.current is not None and now > self.current.expires:
            self.discard(self.current)
        return now

    def _window(self, channel):
        if type(channel) is not int or not 0 <= channel < len(self.loops):
            raise ValueError("invalid channel")
        return self.loops[channel]

    def discard(self, order, *, interrupt=True):
        if get_ident() != self.owner:
            raise RuntimeError("only the owner may cancel")
        if order is None or order is not self.current:
            return False
        self.current = None
        if interrupt:
            order.halt.set()
        return True

    def accept(self, event, *, interrupt=True):
        self._tick()
        loop = self._window(event.channel)
        if not self.active[event.channel]:
            return Dispatch(False, False, None)
        if event.text is None:
            self.active[event.channel] = False
            if loop.life.marks:
                loop.revoke([m.event for m in loop.life.marks])
        elif not loop.observe(event.number, event.text, 0., True):
            return Dispatch(False, False, None)
        order = self.current
        if order is None or order.channel != event.channel:
            return Dispatch(True, False, None)
        self.discard(order, interrupt=interrupt)
        provisional = None
        if self.active[event.channel]:
            provisional = Result.decode(loop.net, loop.recall(order.query))
        return Dispatch(True, True, provisional)

    def start(self, channel, query, ttl=60.):
        now = self._tick()
        loop = self._window(channel)
        if self.current is not None or not self.active[channel]:
            raise PermissionError("busy or withdrawn")
        if (not isinstance(query, str) or not query or not loop.life.marks or
                not math.isfinite(ttl) or not 0 < ttl <= 300):
            raise ValueError("missing task, history or valid horizon")
        self.sequence += 1
        view = loop.recall(query).detach().clone()
        self.current = Work(self.sequence, channel, loop.life.version, now+ttl, query, view, Event())
        return self.current

    def valid(self, order):
        self._tick()
        return (order is not None and order is self.current and not order.halt.is_set() and
                self.active[order.channel] and self.loops[order.channel].life.version == order.version)

    def commit(self, order, answer, perform):
        """Consume before handing off exactly one synchronous local action."""
        if not self.valid(order):
            return None
        loop = self.loops[order.channel]
        r = answer.result
        if (answer.revised.shape != (1,loop.net.c.hidden) or answer.revised.dtype != torch.float32 or
                answer.revised.requires_grad or not torch.isfinite(answer.revised).all() or
                type(r.page) is not int or not 0 <= r.page < 8 or
                type(r.word) is not int or not -1 <= r.word < 8 or
                type(answer.forced) is not int or not 0 <= answer.forced < 8 or
                len(r.prediction) != 7 or not all(0 <= p <= 1 for p in r.prediction) or
                not 0 <= r.certainty <= 1):
            raise ValueError("invalid reply")
        if not self.valid(order):
            return None
        self.discard(order, interrupt=False)
        self.attempts += 1
        receipt = perform(order.channel, r.page)
        loop.published = answer.revised.detach().clone()
        loop.operations += int(r.page < 7)
        return receipt
