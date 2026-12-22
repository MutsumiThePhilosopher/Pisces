"""Exercise the real Cognition scheduler, journal, gateway and alternate lane."""
import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

from continuity_fixture import AsyncCase, Provider, invoke
from pisces_h01.continuity.actions import Broker
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.journal import Journal, change, replay, uuid4
from pisces_h01.continuity.peer_relay import ticket
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads


class RelaySchedule(AsyncCase):
    def exercise(self, scenario):
        async def run(j,t,g,p):
            threads=Threads(j)
            threads.transition(t,1,"dormant","unrelated thread")
            cue="experimental compass calibration"
            origin=threads.open(cue,delta=dict(note=cue+" shows east alignment."))
            source=threads.get(origin)[1].ref
            threads.transition(origin,1,"dormant","held observation")
            producer=threads.open(cue)
            target=threads.open("Independent route assessment")
            threads.transition(target,1,"dormant","waiting for peer")
            g.peer_relay.subscribe(producer,target)
            readers=[target]
            if scenario in ("fanout","fanout-corrected"):
                peer=threads.open("Independent reading of the same source")
                threads.transition(peer,1,"dormant","waiting for peer")
                g.peer_relay.subscribe(producer,peer)
                readers.append(peer)
            outcome=await g.submit(replace(invoke(producer),preferred_backend="deepseek"))
            self.assertTrue(outcome.usable,outcome)
            unit=j.get("unit",outcome.id).data
            self.assertTrue(any(source in x.get("recalls",{}) for x in unit["manifest"]["included"]))
            broker=Broker(g,self.native)
            receipt=await broker.record(uuid4(),"finished",request=outcome.id,thread=producer,
                                        epoch=j.epoch,grant=j.grant,rc=0)
            claim=dict(cue="relay calibration",statement="Peer concludes east alignment.",
                       assessment="tentative",supports=[source],challenges=[])
            handoff=threads.revise(producer,1,dict(impression=claim,status="dormant",
                                  reason="assessment pending independent check"),
                                  unit=outcome.id,receipts=[receipt])
            outcomes=[]
            async def step(tid):
                result=await g.submit(invoke(tid))
                outcomes.append(result)
                service=uuid4()
                w=threads.get(tid)[1]
                j.emit("runtime.clock",[change("service",service,None,
                       dict(owner=j.epoch,thread=tid,state="local_final"))],[w.ref])
                return SimpleNamespace(id=service,finish="local_final",units=[result.id])
            host=SimpleNamespace(g=g,authorize=None,step=step,wake=asyncio.Event())
            cog=Cognition(host)
            if scenario in ("stale-offer-revised", "stale-offer-frozen"):
                from pisces_h01.continuity.migration import Transfer, abort
                self.assertEqual(g.peer_relay.advance(), target)
                offer = ticket(j,target)
                self.assertEqual(offer.ref, threads.get(target)[0].ref)
                self.assertEqual(offer.data["source"], handoff)
                if scenario == "stale-offer-frozen":
                    request = invoke(target)
                    g.sessions.bind(request)
                    Transfer(g).prepare(target, "deepseek", request.native["system"])
                else:
                    threads.revise(target,threads.get(target)[0].version,
                                   {"goal":"A new independent question"})
                preserved = threads.get(target)[0]
                threads.revise(origin,threads.get(origin)[0].version,
                               {"note":cue+" corrected to west alignment."})
                self.assertIsNone(g.peer_relay.advance())
                self.assertEqual(threads.get(target)[0], preserved)
                retired = ticket(j,target)
                self.assertEqual(retired.data, dict(offer.data,state="stale"))
                self.assertFalse(p.calls)
                self.assertEqual(j.detail(retired.ref)["facts"]["kind"],"peer_relay_settlement")
                # Retirement is idempotent, not a renewed offer or cost.
                self.assertIsNone(g.peer_relay.advance())
                self.assertEqual(ticket(j,target), retired)
                if scenario == "stale-offer-frozen":
                    self.assertEqual(j.get("migration",target).data["state"],"prepared")
                    self.assertTrue(abort(j,target,"operator_abort"))
                await cog.opportunity()
                self.assertEqual(cog.current[0],target)
                await cog.foreground
                await cog.finish()
                self.assertEqual(len(p.calls),1)
                self.assertEqual(len(outcomes),1)
                self.assertTrue(outcomes[0].usable)
                self.assertNotIn("peer_relay",p.calls[0][0].manifest)
                self.assertEqual(threads.get(target)[0],preserved)
                self.assertEqual(ticket(j,target),retired)
                self.assertFalse(j.items("reply"))
                self.assertTrue(all(r.data["thread"]!=target for r in j.items("action").values()))
                self.assertEqual(replay(self.control).checksum(),j.checksum())
                return
            if scenario=="native":
                from pisces_h01.continuity.native import Host
                async def invalidate_native(*_):
                    threads.revise(origin,threads.get(origin)[0].version,
                                   dict(note=cue+" corrected during native processing."))
                    return "Previously recommended east."
                p.respond=invalidate_native
                async with Host(g,self.native) as native:
                    runner=Cognition(native)
                    native.authorize=runner.authorize
                    await runner.opportunity()
                    self.assertEqual(runner.current[0],target)
                    stretch=await runner.foreground
                    self.assertEqual(stretch.finish,"stale",stretch)
                    self.assertEqual(len(stretch.units),1)
                    peer=j.get("unit",stretch.units[0]).data
                    self.assertEqual(peer["provider"],"codex")
                    self.assertEqual(peer["manifest"]["peer_relay"],handoff)
                    self.assertTrue(peer["mirror"])
                    self.assertEqual(peer["state"],"completed")
                    self.assertEqual(stretch.jobs,[])
                    await runner.finish()
                    self.assertEqual(ticket(j,target).data["state"],"stale")
                self.assertEqual(len(p.calls),1)
                self.assertEqual(replay(self.control).checksum(),j.checksum())
                return
            if scenario in ("fanout","fanout-corrected"):
                delivered=[]
                async def verify_handoff(pkt,activity,req):
                    view=json.loads(req["messages"][-1]["content"].split("\n",1)[1])
                    card,=[c for c in view["image_workspace"] if c["body"].get("peer")]
                    self.assertEqual(card["refs"],[handoff])
                    self.assertEqual(pkt.manifest["peer_relay"],handoff)
                    delivered.append((pkt.envelope["thread"],pkt.envelope["session"]))
                    return "This reader reviewed the same evidence version."
                p.respond=verify_handoff
                steps=2 if scenario=="fanout" else 1
                for _ in range(steps):
                    await cog.opportunity()
                    self.assertIsNotNone(cog.foreground)
                    await cog.foreground
                    await cog.finish()
                    await cog.opportunity()
                    self.assertIsNone(cog.foreground)  # configured cooling interval
                    self.clock.advance(g.grant.rest_ms+1)
                if steps==1:
                    threads.revise(origin,threads.get(origin)[0].version,
                        {"note":cue+" source was corrected after the first recipient."})
                # No duplicate dispatch after consumption; in the correction
                # arm the second consumer should never see the old version.
                await cog.opportunity()
                self.assertIsNone(cog.foreground)
                self.assertEqual(len(g.providers["deepseek"].calls),1)
                self.assertEqual(len(p.calls),steps)
                self.assertTrue(all(o.usable and o.receipt.provider=="codex" for o in outcomes))
                seen={tid for tid,_ in delivered}
                self.assertEqual(len(seen),steps)
                self.assertEqual(len({sid for _,sid in delivered}),steps)
                for tid in readers:
                    self.assertEqual(threads.get(tid)[0].data["state"],"dormant")
                    local=ticket(j,tid)
                    if tid in seen:
                        self.assertEqual(local.data["state"],"settled")
                    else:
                        self.assertIsNone(local)
                self.assertFalse(j.items("reply"))
                self.assertTrue(all(r.data["thread"]==producer for r in j.items("action").values()))
                self.assertEqual(replay(self.control).checksum(),j.checksum())
                return
            if scenario=="stale-before":
                threads.revise(origin,threads.get(origin)[0].version,
                               dict(note=cue+" corrected to west alignment."))
                await cog.opportunity()
                self.assertIsNone(cog.foreground)
                self.assertFalse(outcomes)
                self.assertIsNone(ticket(j,target))
                self.assertFalse(p.calls)
                return
            if scenario=="stale-during":
                async def invalidate(*_):
                    threads.revise(origin,threads.get(origin)[0].version,
                                   dict(note=cue+" corrected to west alignment."))
                    return "Previously recommended east."
                p.respond=invalidate
            await cog.opportunity()
            self.assertEqual(cog.current[0],target)
            await cog.foreground
            frozen_thread = None
            if scenario == "prepared-after":
                # The peer read ended, and a genuine transfer is now prepared
                # before the local receipt settlement attempts dormancy.
                from pisces_h01.continuity.migration import Transfer
                frozen_thread = threads.get(target)[0]
                request = invoke(target)
                Transfer(g).prepare(target, "deepseek", request.native["system"])
            await cog.finish()
            self.assertEqual(len(p.calls),1)
            self.assertEqual(len(outcomes),1)
            self.assertEqual(len(g.providers["deepseek"].calls),1)
            self.assertEqual(outcomes[0].receipt.provider,"codex")
            packet,request=p.calls[0]
            frame=json.loads(request["messages"][-1]["content"].split("\n",1)[1])
            seen=[c for c in frame["image_workspace"] if c["body"].get("peer")]
            self.assertEqual(len(seen),1)
            self.assertEqual(seen[0]["refs"],[handoff])
            self.assertEqual(seen[0]["body"]["statement"],claim["statement"])
            self.assertEqual(packet.manifest["peer_relay"],handoff)
            self.assertEqual(outcomes[0].usable,scenario in ("normal", "prepared-after"))
            self.assertEqual(ticket(j,target).data["state"],"settled" if scenario in ("normal", "prepared-after") else "stale")
            if frozen_thread is not None:
                self.assertEqual(threads.get(target)[0], frozen_thread)
                self.assertEqual(j.get("migration",target).data["state"],"prepared")
                self.assertEqual(j.detail(ticket(j,target).ref)["facts"]["kind"],"peer_relay_settlement")
                self.assertEqual(ticket(j,target).data["source"],handoff)
            else:
                self.assertEqual(threads.get(target)[0].data["state"],"dormant")
            self.assertEqual(replay(self.control).checksum(),j.checksum())
            self.assertIsNone(g.peer_relay.advance())
            self.assertFalse(j.items("reply"))
            self.assertTrue(all(r.data["thread"]!=target for r in j.items("action").values()))

        profile=Backend("codex","gpt-offline-terra","codex_ephemeral",4,("synthetic",),
                        max_output=1024)
        flash=Backend("deepseek","deepseek-flash","text",4,("synthetic",),max_output=1024)
        timed={}
        if scenario in ("fanout","fanout-corrected"):
            mono=lambda:self.clock()/1000
            timed=dict(duration=910000,rest_ms=300_000,clock=dict(now=self.clock,monotonic=mono),
                       journal=Journal(self.control,clock=self.clock,monotonic=mono))
        self.drive(run,profile=profile,extra=(Provider(flash),),calls=8,receive=1024,rounds=3,
                   scheduling=Scheduling(image_cognition=True,exploration=False,broadcast=False),
                   options=dict(workspace=True),**timed)

    def test_scheduler_releases_independent_target_once_and_uses_other_lane(self):
        self.exercise("normal")

    def test_native_host_presents_peer_and_stale_reply_never_reaches_shell(self):
        self.exercise("native")

    def test_correction_before_admission_never_launches_peer(self):
        self.exercise("stale-before")

    def test_correction_during_model_makes_peer_output_unusable(self):
        self.exercise("stale-during")

    def test_one_signed_source_fans_out_to_two_independent_consumers(self):
        self.exercise("fanout")

    def test_source_correction_after_first_read_prevents_second_stale_delivery(self):
        self.exercise("fanout-corrected")

    def test_prepared_migration_after_peer_read_settles_access_without_thread_write(self):
        self.exercise("prepared-after")

    def test_stale_offer_does_not_block_independently_revised_thread(self):
        self.exercise("stale-offer-revised")

    def test_stale_offer_retires_without_modifying_prepared_migration(self):
        self.exercise("stale-offer-frozen")
