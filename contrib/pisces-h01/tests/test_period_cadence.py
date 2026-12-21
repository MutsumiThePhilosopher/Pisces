"""Same-budget transition and cadence tests adapted from OWL's f7f8547 review."""

import asyncio
import json
import tempfile
import unittest
from dataclasses import asdict, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import test_period_resume as fixture
from continuity_fixture import AsyncCase, invoke

from monitor import readout
from pisces_h01 import limits
from pisces_h01.codec import Rejected, canonical, hashed, millis
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.journal import Journal, change, replay, uuid4
from pisces_h01.continuity.native import Slice
from pisces_h01.continuity.policy import TERRA_HOLD, Backend, Grant
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from sandbox import managed_period as owner
from sandbox import period_cadence as cadence
from sandbox import period_epoch as epoch
from sandbox import period_resume as resume
from sandbox import period_span as span


class Authorize(unittest.TestCase):
    def setUp(self):
        case = fixture.Handoff()
        case.setUp()
        self.addCleanup(case.doCleanups)
        self.fx = case
        c = self.c = case.c
        self.parent = parent = c.obj
        self.old = old = case.case.grant(case.paid)
        self.enterContext(patch.object(cadence, "PARENT", hashed(parent)))
        self.enterContext(patch.object(cadence, "EARLIEST", c.now - 1))
        self.enterContext(patch.object(cadence, "UNTIL", parent["until"]))
        self.enterContext(patch.object(cadence, "inbox_start", lambda a, b: a))
        self.enterContext(
            patch.object(
                limits,
                "PATH",
                Path(self.enterContext(tempfile.TemporaryDirectory())) / "policy",
            )
        )
        carry = dict(
            c.template[1]["carry"],
            span=parent["id"],
            authority=hashed(parent),
            isolated_tokens=TERRA_HOLD,
            block=1,
            study=parent["study"],
        )
        c.template = (old, {"carry": carry})
        c.report.pop("terminal_review")
        c.report.update(
            generation=69,
            epoch=26,
            last_grant=old.id,
            ready=True,
            pending=dict.fromkeys(resume.PENDING, 0),
        )
        paid = self.paid = replace(case.paid, flash=13874210, terra=2732839, groups=5)
        c.book = replace(
            c.book,
            prior=parent,
            end="drain",
            isolated_tokens=TERRA_HOLD,
            checkpoints={parent["funding"]["anchor"]: paid, old.id: span.Meter()},
        )
        c.obj = dict(
            parent,
            schema=cadence.SCHEMA,
            allow=cadence.ALLOW,
            generation=69,
            id=uuid4(),
            previous=old.id,
            predecessor_span=parent["id"],
            **paid.terms(unlimited=True),
        )
        del c.obj["reviewed"]

    def test_only_zero_gap_changes_on_clean_handoff(self):
        c = self.c
        self.assertEqual(c.bind(), (hashed(c.obj), self.paid, c.book.inbox))
        self.assertLess(len(canonical(c.obj).encode()), 2048)
        before = self.fx.case.grant(self.paid)
        g = cadence.authorize(c.obj, before)
        self.assertEqual(g, replace(before, rest_ms=0))
        self.assertEqual(Grant.load(json.loads(canonical(asdict(g)))), g)
        self.assertEqual(cadence.authorize(c.obj, g), g)
        self.assertEqual(cadence.authorize(self.parent, before), before)
        self.assertEqual(
            (self.old.rest_ms, before.rest_ms, limits.Limits().rest_seconds),
            (300000, 300000, 300),
        )
        self.assertEqual(
            (g.terra_spent, g.flash_paid_micro), (self.paid.terra, self.paid.flash)
        )
        self.assertTrue(g.permits_initiative(1000000))
        self.assertEqual((g.paired_dm, g.reply_parts, g.web_reads), (True, 3, 0))
        for rest in (-1, True, 1, 1000, 299999):
            with self.subTest(rest=rest), self.assertRaises(Rejected):
                replace(g, rest_ms=rest)
        limits.PATH.touch()
        with self.assertRaises(Rejected):
            cadence.authorize(c.obj, before)

    def test_non_drains_and_funding_or_history_changes_denied(self):
        c = self.c
        for end in (
            "budget",
            "segment_failed",
            resume.PHASE,
            "rounds",
            "time_margin",
            "operator_stop",
        ):
            with (
                self.subTest(end=end),
                patch.object(c, "book", replace(c.book, end=end)),
                self.assertRaises(Rejected),
            ):
                c.bind()
        for key, value in {
            "generation": 68,
            "allow": epoch.FOLLOW,
            "schema": epoch.CONTINUE,
            "previous": uuid4(),
            "predecessor_span": uuid4(),
            "pair": hashed("other"),
            "study": uuid4(),
            "paid_micro_cny": 0,
            "terra_spent": self.paid.terra - TERRA_HOLD,
            "initiatives": 3,
            "until": c.obj["until"] + 1,
            "reviewed": hashed("other"),
            "reading": hashed("other"),
            "target": hashed("other"),
            "rest_ms": 0,
        }.items():
            with self.subTest(key=key), self.assertRaises(Rejected):
                c.bind(**{key: value})
        with (
            patch.object(cadence, "PARENT", hashed("other")),
            self.assertRaises(Rejected),
        ):
            c.bind()
        with (
            patch.object(c, "book", replace(c.book, isolated_tokens=0)),
            self.assertRaises(Rejected),
        ):
            c.bind()
        self.assertFalse(epoch.valid_clock(c.obj, c.obj["until"]))
        self.assertFalse(epoch.valid_clock(c.obj, cadence.EARLIEST - 1))

    def test_readout_across_blocks_and_unmodified_parent(self):
        c = self.c
        root = limits.PATH.parent
        folder = root / ("span-" + self.parent["id"])
        folder.mkdir(mode=0o700)
        owner.save(
            folder, "authority", {"terms": self.parent, "stamp": hashed(self.parent)}
        )
        auth = {"terms": c.obj, "started": c.now}
        older = c.template[1]
        g = cadence.authorize(c.obj, self.fx.case.grant(self.paid))
        for i in (1, 2):
            info = {
                "start": c.now + i,
                "carry": dict(
                    older["carry"],
                    span=c.obj["id"],
                    authority=hashed(c.obj),
                    inbox_start=c.now,
                    block=i,
                ),
            }
            seal = {"reason": "drain" if i == 1 else "rounds", "ok": True}
            args = root / "child", auth, info, g, older, seal
            self.assertFalse(readout.funded_boundary(*args))
            with self.assertRaises(Rejected):
                readout.funded_boundary(
                    *args[:3], replace(g, rest_ms=300000), *args[4:]
                )
            older = info
        self.assertEqual(self.old.rest_ms, 300000)


class Cadence(AsyncCase):
    def host(self, g):
        async def step(tid):
            j = g.j
            sid = uuid4()
            j.emit(
                "focus.acquired",
                [
                    change(
                        "service",
                        sid,
                        None,
                        {
                            "owner": j.epoch,
                            "state": "active",
                            "segment": sid,
                            "thread": tid,
                            "role": "monolith",
                            "at": j.clock(),
                        },
                    )
                ],
            )
            old = j.get("service", sid)
            j.emit(
                "focus.yielded",
                [
                    change(
                        "service",
                        sid,
                        old,
                        dict(
                            old.data,
                            state="closed",
                            run=None,
                            code=0,
                            units=[],
                            jobs=[],
                            errors=[],
                            reason="local_final",
                        ),
                    )
                ],
                [old.ref],
            )
            return Slice(sid, "monolith", tid, None, 0, [], [], [], "local_final")

        return SimpleNamespace(
            g=g,
            authorize=None,
            watcher=True,
            closed=False,
            launches={},
            wake=asyncio.Event(),
            step=step,
            broker=SimpleNamespace(running={}),
        )

    def calendar(self):
        self.clock.t = millis()
        mono = lambda: self.clock() / 1000
        return {
            "clock": {"now": self.clock, "monotonic": mono},
            "journal": Journal(self.control, clock=self.clock, monotonic=mono),
            "options": {"workspace": True},
            "duration": 900000,
            "rounds": 2,
            "rest_ms": 0,
        }

    def exercise(self, legacy):
        async def run(j, t, g, p):
            h = self.host(g)
            owner = Cognition(h)
            await owner.opportunity()
            await owner.foreground
            await owner.finish()
            first = j.get("runtime", g.grant.id).data
            finished = self.clock()
            self.assertEqual(first["rest_until"], finished + (300000 if legacy else 0))
            self.assertEqual(first["phase"], "rest" if legacy else "waiting")
            self.assertEqual(owner.status()["rest_ms"], 300000 if legacy else 0)
            await owner.opportunity()
            if legacy:
                self.assertIsNone(owner.foreground)
                self.assertEqual(owner.started, 1)
                self.clock.advance(299999)
                await owner.opportunity()
                self.assertIsNone(owner.foreground)
                self.clock.advance(1)
                await owner.opportunity()
            self.assertEqual(owner.started, 2)
            self.assertEqual(self.clock() - finished, 300000 if legacy else 0)
            await owner.foreground
            await owner.finish()
            self.assertEqual((owner.started, owner.ended), (2, 2))
            self.assertEqual(owner.stop_reason(), "rounds")
            self.assertFalse(p.calls or g.ledger.pending())
            self.assertEqual(replay(self.control).checksum(), j.checksum())

        kw = self.calendar()
        if legacy:
            kw["rest_ms"] = 300000
        self.drive(run, **kw)

    def test_next_ready_activity_runs_at_same_clock_without_artificial_wait(self):
        self.exercise(False)

    def test_native_two_completed_rounds_need_no_clock_advance(self):
        from test_managed_native import bash

        from pisces_h01.continuity.native import Host

        async def run(j, tid, g, provider):
            started = []

            async def respond(packet, _activity, _body):
                if packet.envelope["role"] == "recap":
                    return canonical(
                        {"summary": "Local result.", "themes": [], "step_ids": []}
                    )
                self.assertEqual(packet.envelope["thread"], tid)
                started.append(self.clock())
                return bash("FINAL='completed'")

            provider.respond = respond
            async with Host(g, self.native) as host:
                out = await Cognition(host).run()
                self.assertEqual(
                    (out["phase"], out["started"], out["ended"]), ("rounds", 2, 2)
                )
                self.assertEqual(started, [self.clock(), self.clock()])
                self.assertFalse(out["failures"] or g.ledger.pending())
                self.assertEqual(j.get("runtime", g.grant.id).data["phase"], "waiting")
                self.assertEqual(replay(self.control).checksum(), j.checksum())

        self.drive(run, **self.calendar())

    def test_explicit_legacy_rest_still_blocks_under_original_signed_value(self):
        self.exercise(True)

    def test_no_work_waits_for_event_without_busy_loop(self):
        async def run(j, t, g, p):
            Threads(j).transition(t, 1, "archived", "finished")
            h = self.host(g)
            waits = []

            async def wait(s):
                waits.append(s)
                self.assertGreater(s, 0)
                await g.control("force")

            owner = Cognition(h, wait=wait)
            owner.next_open = owner.next_tick = g.controls.monotonic() + 60
            report = await asyncio.wait_for(owner.run(), 5)
            self.assertEqual(waits, [owner.cfg.projection_ms / 1000])
            self.assertEqual(
                (report["phase"], report["started"], report["ended"]), ("force", 0, 0)
            )
            self.assertFalse(p.calls)
            self.assertEqual(replay(self.control).checksum(), j.checksum())

        self.drive(run, **self.calendar())

    def test_continuous_two_thread_focus_lease_still_rotates(self):
        async def run(j, t, g, p):
            second = Threads(j).open("Another ready activity")
            h = self.host(g)
            owner = Cognition(h)
            choices = []
            start = self.clock()
            for _ in range(4):
                await owner.opportunity()
                choices.append(owner.current[0])
                await owner.foreground
                await owner.finish()
                self.assertEqual(self.clock(), start)
            self.assertEqual(set(choices), {t, second})
            self.assertEqual([choices.count(t), choices.count(second)], [2, 2])
            self.assertEqual((owner.started, owner.ended), (4, 4))
            self.assertFalse(p.calls or g.ledger.pending())
            self.assertEqual(replay(self.control).checksum(), j.checksum())

        self.drive(
            run,
            **dict(
                self.calendar(),
                rounds=4,
                scheduling=Scheduling(lease=2, repeat_limit=10),
            ),
        )

    def test_actual_provider_interval_is_not_removed(self):
        async def run(j, t, g, p):
            self.assertTrue((await g.submit(invoke(t))).usable)
            with self.assertRaisesRegex(Rejected, "rate_limit"):
                await g.submit(invoke(t))
            self.assertEqual(len(p.calls), 1)
            self.clock.advance(2000)
            self.assertTrue((await g.submit(invoke(t))).usable)
            self.assertEqual(len(p.calls), 2)
            self.assertFalse(g.ledger.pending())

        profile = Backend(
            "codex",
            "gpt-offline-terra",
            "codex_ephemeral",
            9,
            ("synthetic",),
            minimum_interval_ms=2000,
            max_output=10000,
        )
        self.drive(run, profile=profile, calls=9, **self.calendar())
