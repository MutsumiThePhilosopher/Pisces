"""Actual local Gateway selection: no binding to a known blocked fresh lane."""
from test_native_sources import AsyncCase, Provider, Scheduling, Threads, invoke
from pisces_h01.codec import Rejected
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.sessions import session_key
from pisces_h01.continuity.cognition_compute import NoFeasibleLane, prelaunch_possible
from pisces_h01.continuity.journal import Journal
from pisces_h01.codec import millis
from deep_fixture import profile


class Feasibility(AsyncCase):
    def rates(self, peer_rate=0):
        return dict(profile=Backend("codex","gpt-offline-terra","codex_ephemeral",12,
                                    ("synthetic",),max_output=10000,minimum_interval_ms=60000),
                    extra=(Provider(profile(calls=6,minimum_interval_ms=peer_rate)),),
                    calls=12,scheduling=Scheduling(image_cognition=True),
                    options={"workspace":True})

    def test_fresh_lane_avoids_known_rate_limit_pinned_unchanged(self):
        async def run(j,a,g,p):
            self.assertTrue((await g.submit(invoke(a,preferred_backend="codex"))).usable)
            b=Threads(j).open("Second reading")
            r=await g.submit(invoke(b))
            self.assertTrue(r.usable)
            self.assertEqual(r.receipt.provider,"deepseek")
            with self.assertRaisesRegex(Rejected,"rate_limit"):
                await g.submit(invoke(a))
            self.assertEqual(j.get("session",session_key(a,"monolith")).data["provider"],"codex")
            self.assertEqual(len(g.ledger.current()),2)
            self.assertFalse(g.ledger.pending())
        self.drive(run,**self.rates())

    def test_all_lanes_temporarily_blocked_no_pin_no_reserve(self):
        async def run(j,a,g,p):
            self.assertTrue((await g.submit(invoke(a,preferred_backend="codex"))).usable)
            b=Threads(j).open("Second reading")
            self.assertTrue((await g.submit(invoke(b,preferred_backend="deepseek"))).usable)
            c=Threads(j).open("Third reading")
            self.assertFalse(prelaunch_possible(g,c))
            with self.assertRaisesRegex(NoFeasibleLane,"compute_no_feasible_lane"):
                await g.submit(invoke(c))
            self.assertIsNone(j.get("session",session_key(c,"monolith")))
            self.assertEqual(len(g.ledger.current()),2)
            self.assertFalse(g.ledger.pending())
            self.clock.advance(60000)
            self.assertTrue(prelaunch_possible(g,c))
            r=await g.submit(invoke(c))
            self.assertTrue(r.usable)
            self.assertEqual(len(g.ledger.current()),3)
        self.clock.t=millis()
        mono=lambda:self.clock()/1000
        self.drive(run,**self.rates(60000),clock={"now":self.clock,"monotonic":mono},
                   journal=Journal(self.control,clock=self.clock,monotonic=mono),
                   duration=180000)

    def test_cost_reservation_avoids_fresh_blocked_lane(self):
        deep=profile(calls=12,tariff="synthetic.test",cache_price=1000000,
                     input_price=1000000,output_price=1000000,cost_cap=1)
        codex=Provider(Backend("codex","gpt-offline-terra","codex_ephemeral",6,
                               ("synthetic",),max_output=10000))
        async def run(j,a,g,p):
            r=await g.submit(invoke(a))
            self.assertTrue(r.usable)
            self.assertEqual(r.receipt.provider,"codex")
            self.assertEqual(len(p.calls),0)
            self.assertEqual(len(g.ledger.current()),1)
        self.drive(run,profile=deep,extra=(codex,),calls=12,
                   scheduling=Scheduling(image_cognition=True),options={"workspace":True})

    def test_mandatory_source_scope_selects_allowed_lane(self):
        from dataclasses import replace
        extra=Provider(replace(profile(calls=6),domains=("synthetic","public")))
        async def run(j,a,g,p):
            src=Threads(j).open("Public source",domains=("public",))
            source=j.get("workset",src).ref
            r=await g.submit(invoke(a,sources=(source,)))
            self.assertTrue(r.usable)
            self.assertEqual(r.receipt.provider,"deepseek")
            self.assertEqual(len(p.calls),0)
            self.assertEqual(len(g.ledger.current()),1)
        self.drive(run,calls=12,extra=(extra,),scheduling=Scheduling(image_cognition=True),
                   options={"workspace":True})

    def test_unknown_reservation_prohibits_fresh_binding(self):
        from pisces_h01.continuity.ledger import unknown
        async def respond(packet,activity,q):
            return unknown(packet,"fixture_transport_unknown")
        async def run(j,a,g,p):
            r=await g.submit(invoke(a,preferred_backend="codex"))
            self.assertFalse(r.usable)
            self.assertEqual(len(g.ledger.pending()),1)
            b=Threads(j).open("Unrelated fresh thread")
            self.assertFalse(prelaunch_possible(g,b))
            with self.assertRaisesRegex(Rejected,"reconciliation_required"):
                await g.submit(invoke(b))
            self.assertIsNone(j.get("session",session_key(b,"monolith")))
            self.assertEqual(len(g.ledger.current()),1)
        self.drive(run,**self.rates(),respond=respond)
