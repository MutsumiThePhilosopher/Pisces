"""No artificial default rest; old signed cadence, waits and gates remain."""
import asyncio
from dataclasses import asdict, replace
import json
from unittest import TestCase


from continuity_fixture import AsyncCase, invoke
from pisces_h01 import limits, library
from pisces_h01.codec import Rejected, millis
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.journal import Journal, replay, uuid4
from pisces_h01.continuity.policy import Backend, Grant
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
import test_period_grant as grants
import test_scheduler_consolidation as fixtures


class Policy(TestCase):
    def test_zero_default_legacy_grants_and_explicit_operator_setting(self):
        f=grants.ForegroundGrant()
        f.setUp()
        # A new synthetic grant can run continuously by default. Existing
        # private operator settings require a signed cadence handoff.
        profile=Backend("codex","gpt-offline-terra","codex_ephemeral",2,("synthetic",))
        g=Grant(uuid4(),millis()+300000,300000,2,"codex",(profile,))
        self.assertEqual((limits.Limits(rest_seconds=0).rest_seconds,g.rest_ms),(0,0))
        self.assertEqual((limits.Limits().rest_seconds,f.check().rest_ms),(300,300000))
        with self.assertRaises(Rejected):
            f.check(controls=limits.Limits(rest_seconds=0))
        self.assertEqual(Grant.load(json.loads(json.dumps(asdict(g)))),g)
        old=f.check(controls=limits.Limits(rest_seconds=300))
        wire=json.loads(json.dumps(asdict(old)))
        self.assertEqual((Grant.load(wire),Grant.load(wire).fingerprint),(old,old.fingerprint))
        wire.pop("rest_ms")
        self.assertEqual(Grant.load(wire).fingerprint,old.fingerprint)
        self.assertNotEqual(g.fingerprint,replace(g,rest_ms=300000).fingerprint)
        self.assertEqual(limits.Limits().narrow(rest_seconds=420).rest_seconds,420)
        with self.assertRaises(Rejected):
            limits.Limits(rest_seconds=420).narrow(rest_seconds=0)
        for v in (-1,1,299,10801,False):
            with self.assertRaises(Rejected):
                limits.Limits(rest_seconds=v)
        for v in (-1,1,299999,10800001,False):
            with self.assertRaises(Rejected):
                replace(g,rest_ms=v)
        for rest in (0,300,420):
            self.assertEqual(library.validate_window(dict(round=1,limit=2,
                seconds_left=1000,requests_left=10,rest_seconds=rest))["rest_seconds"],rest)


class Cadence(AsyncCase):
    def calendar(self):
        self.clock.t=millis()
        mono=lambda:self.clock()/1000
        return dict(clock=dict(now=self.clock,monotonic=mono),
                    journal=Journal(self.control,clock=self.clock,monotonic=mono),
                    options=dict(workspace=True),duration=900000,rounds=2)

    def exercise(self,legacy):
        async def run(j,t,g,p):
            h=fixtures.Dynamic.host(self,g)
            owner=Cognition(h)
            await owner.opportunity()
            await owner.foreground
            await owner.finish()
            first=j.get("runtime",g.grant.id).data
            finished=self.clock()
            self.assertEqual(first["rest_until"],finished+(300000 if legacy else 0))
            self.assertEqual(first["phase"],"rest" if legacy else "waiting")
            self.assertEqual(owner.status()["rest_ms"],300000 if legacy else 0)
            await owner.opportunity()
            if legacy:
                self.assertIsNone(owner.foreground)
                self.assertEqual(owner.started,1)
                self.clock.advance(299999)
                await owner.opportunity()
                self.assertIsNone(owner.foreground)
                self.clock.advance(1)
                await owner.opportunity()
            self.assertEqual(owner.started,2)
            self.assertEqual(self.clock()-finished,300000 if legacy else 0)
            await owner.foreground
            await owner.finish()
            self.assertEqual((owner.started,owner.ended),(2,2))
            self.assertEqual(owner.stop_reason(),"rounds")
            self.assertFalse(p.calls or g.ledger.pending())
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        kw=self.calendar()
        if legacy:
            kw["rest_ms"]=300000
        self.drive(run,**kw)

    def test_next_ready_activity_runs_at_same_clock_without_artificial_wait(self):
        self.exercise(False)

    def test_explicit_legacy_rest_still_blocks_under_original_signed_value(self):
        self.exercise(True)

    def test_no_work_waits_for_event_without_busy_loop(self):
        async def run(j,t,g,p):
            Threads(j).transition(t,1,"archived","finished")
            h=fixtures.Dynamic.host(self,g)
            waits=[]
            async def wait(s):
                waits.append(s)
                self.assertGreater(s,0)
                await g.control("force")
            owner=Cognition(h,wait=wait)
            owner.next_open=owner.next_tick=g.controls.monotonic()+60
            report=await asyncio.wait_for(owner.run(),5)
            self.assertEqual(waits,[owner.cfg.projection_ms/1000])
            self.assertEqual((report["phase"],report["started"],report["ended"]),("force",0,0))
            self.assertFalse(p.calls)
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,**self.calendar())

    def test_continuous_two_thread_focus_lease_still_rotates(self):
        async def run(j,t,g,p):
            second=Threads(j).open("Another ready activity")
            h=fixtures.Dynamic.host(self,g)
            owner=Cognition(h)
            choices=[]
            start=self.clock()
            for _ in range(4):
                await owner.opportunity()
                choices.append(owner.current[0])
                await owner.foreground
                await owner.finish()
                self.assertEqual(self.clock(),start)
            self.assertEqual(set(choices),{t,second})
            self.assertEqual([choices.count(t),choices.count(second)],[2,2])
            self.assertEqual((owner.started,owner.ended),(4,4))
            self.assertFalse(p.calls or g.ledger.pending())
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,**dict(self.calendar(),rounds=4,
                    scheduling=Scheduling(lease=2,repeat_limit=10)))

    def test_actual_provider_interval_is_not_removed(self):
        async def run(j,t,g,p):
            self.assertTrue((await g.submit(invoke(t))).usable)
            with self.assertRaisesRegex(Rejected,"rate_limit"):
                await g.submit(invoke(t))
            self.assertEqual(len(p.calls),1)
            self.clock.advance(2000)
            self.assertTrue((await g.submit(invoke(t))).usable)
            self.assertEqual(len(p.calls),2)
            self.assertFalse(g.ledger.pending())
        profile=Backend("codex","gpt-offline-terra","codex_ephemeral",9,("synthetic",),
                        minimum_interval_ms=2000,max_output=10000)
        self.drive(run,profile=profile,calls=9,**self.calendar())
