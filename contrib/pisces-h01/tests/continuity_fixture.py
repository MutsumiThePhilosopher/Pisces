"""Offline provider replacing only the wire. All orchestration and local execution are real."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager

from support import Case
from pisces_h01.codec import millis
from pisces_h01.continuity.context import Invocation
from pisces_h01.continuity.gateway import Gateway
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import Journal, uuid4
from pisces_h01.continuity.ledger import Receipt, bound_receipt
from pisces_h01.continuity.policy import Backend, Controls, Grant
from pisces_h01.continuity.threads import Threads


def message(tid, number, value, *, phase="final", revision=1, affects=(), source="instrument"):
    return Observation(source, "sample."+str(number), revision, millis(), value, "synthetic",
                       phase=phase, effects=tuple(affects), threads=(tid,))


def invoke(tid, role="monolith", *, depends=(), body="Synthetic data", **kw):
    return Invocation(role, tid, uuid4(), dict(system="Alternate template. 演练",
                      messages=[dict(role="user",content=body)], max_output=10000),
                      depends=depends, **kw)


class Provider:
    external = False
    version = "test"
    def __init__(self, profile, respond=None):
        self.profile, self.respond = profile, respond
        self.started = asyncio.Event()
        self.released = asyncio.Event()
        self.concurrent = self.peak = 0
        self.calls, self.interrupts = [], []

    async def interrupt(self, request):
        self.interrupts.append(request)
        return "accepted"

    async def run(self, packet, activity):
        self.concurrent += 1
        self.peak = max(self.peak, self.concurrent)
        try:
            q = activity.sending()
            self.calls.append((packet, q))
            await activity.present(packet.envelope["payload_hash"])
            self.started.set()
            result = await self.respond(packet, activity, q) if self.respond else "a complete result"
            if isinstance(result, Receipt):
                return result
            return bound_receipt(packet, "completed", effective=packet.envelope["effort"],
                                 activity=uuid4(), response=result,
                                 usage=dict(in_tok=121, out_tok=58, think_tok=16))
        finally:
            self.concurrent -= 1


class AsyncCase(Case):
    def drive(self, method, **kwargs):
        async def run():
            async with self.env(**kwargs) as group:
                await method(*group)
        return asyncio.run(asyncio.wait_for(run(), timeout=90))

    @asynccontextmanager
    async def env(self, *, respond=None, calls=15, profile=None, extra=(), domain="synthetic",
                  guard=lambda:True, journal=None, options=None, duration=120000,
                  clock=None, receive=10000, **kwargs):
        profile = profile or Backend("codex", "gpt-offline-terra", "codex_ephemeral", calls,
                                     (domain,), max_output=receive)
        p = Provider(profile, respond)
        clock = clock or {}
        g = Grant(uuid4(), clock.get("now",millis)()+duration, duration, calls, profile.provider,
                  (profile, *(x.profile for x in extra)), mode="active", receive=receive, **kwargs)
        journal = journal or Journal(self.control)
        with journal.owner("sample", g.id, domain=domain, policy=dict(fingerprint=g.fingerprint)):
            vid = Threads(journal).open("An interest", delta={"open": ["before", "after"]})
            providers = {x.profile.provider: x for x in (p, *extra)}
            async with Gateway(journal, Controls(g,guard=guard,**clock), providers, **(options or {})) as gate:
                yield journal, vid, gate, p
