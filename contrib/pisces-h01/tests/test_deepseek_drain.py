"""Actual DeepSeek adapter and Gateway, synthetic writer; no external provider."""
import asyncio
import socket
from types import SimpleNamespace

from continuity_fixture import AsyncCase, Provider, invoke
from deep_fixture import HTTP, chat, profile
from pisces_h01.codec import Rejected, canonical, hashed
from pisces_h01.continuity.cognitiond import needs_reconciliation
from pisces_h01.continuity.journal import change, replay, uuid4
from pisces_h01.continuity.ledger import GenerationDrain, bound_receipt, generation_release
from pisces_h01.continuity.policy import MIXED
from pisces_h01.continuity.providers.deepseek import DeepSeek, HTTPResult
from pisces_h01.continuity.providers.tariff import companion
from sandbox.period_channel import Authority, Outgoing, Port, Remote


class HeldWriter(HTTP):
    def __init__(self, stage):
        super().__init__([chat("A completed answer")])
        self.stage=stage
        self.ready,self.resume=asyncio.Event(),asyncio.Event()
        self.mutate_witness=None

    async def exchange(self,request_id,body,p,options,fence,sent,feed):
        if self.stage in ("forged","forged_typed"):
            # Neither matching error text nor a typed exception without the
            # gate's own marker can attest a withheld generation release.
            error=GenerationDrain if self.stage=="forged_typed" else Rejected
            raise error("drain_before_generation")
        if self.stage in ("ack", "lost"):
            # Simulated generation release has already happened. The delayed
            # callback models an absent presentation ACK at drain arrival.
            fence()
            self.calls.append(body)
            self.ready.set()
            await asyncio.wait_for(self.resume.wait(),5)
            await sent()
            if self.stage=="lost":
                raise OSError("synthetic lost stream")
            feed(self.replies[0])
            return HTTPResult(200)
        # Actual DeepSeek adapter performed preflight, but final writer
        # fence and simulated generation write are still pending.
        self.ready.set()
        await asyncio.wait_for(self.resume.wait(),5)
        try:
            return await super().exchange(request_id,body,p,options,fence,sent,feed)
        except GenerationDrain:
            if self.mutate_witness:
                self.mutate_witness()
            raise


class LocalDrain(AsyncCase):
    def exercise(self,stage):
        async def run(j,tid,g,p):
            service=HeldWriter(stage)
            if stage=="wrong_witness":
                service.mutate_witness=lambda:setattr(g.active,"generation_drained",("foreign",))
            g.providers["deepseek"]=DeepSeek(p.profile,service)
            query=g.enqueue(invoke(tid))
            if stage not in ("forged","forged_typed"):
                await asyncio.wait_for(service.ready.wait(),5)
                self.assertFalse(g.active.presented)
                if stage=="force":
                    await g.control("force")
                else:
                    await g.drain()
                service.resume.set()
            result=await asyncio.wait_for(query,5)
            u=j.get("unit",result.id).data
            if stage=="pre":
                self.assertEqual(len(service.calls),0,(
                    result.state,len(service.calls),
                    [j.events[k]["kind"] for k in j.order if j.events[k]["kind"] in
                     ("compute.reserved","runtime.drain","input.presented")]))
                self.assertFalse(result.usable or u.get("presented"))
                self.assertEqual(result.receipt.reason,"changed_before_send")
                self.assertEqual(result.receipt.calls,0)
                self.assertEqual(u["accounting"],"withdrawn")
                self.assertFalse(needs_reconciliation(j) or g.ledger.pending())
            elif stage=="ack":
                self.assertEqual(len(service.calls),1)
                self.assertTrue(result.usable)
                self.assertEqual(result.receipt.calls,1)
                self.assertEqual(u["accounting"],"known")
                self.assertFalse(needs_reconciliation(j))
            elif stage=="lost":
                self.assertEqual(len(service.calls),1)
                self.assertFalse(result.usable)
                self.assertEqual(u["state"],"unknown")
                self.assertIn(result.id,g.ledger.pending())
            else:
                self.assertEqual(len(service.calls),0)
                self.assertFalse(result.usable)
                self.assertNotEqual(result.receipt.reason,"changed_before_send")
                self.assertIsNone(result.receipt.calls)
                self.assertEqual(u["accounting"],"unknown")
                self.assertTrue(needs_reconciliation(j))
                if stage=="force":
                    self.assertEqual(g.controls.reason,"force")
            self.assertEqual(g.ledger.remaining(),g.grant.calls-1)
            self.assertEqual(replay(self.control).checksum(),j.checksum())

        self.drive(run,profile=profile())

    def test_drain_before_deepseek_writer_release(self):
        self.exercise("pre")

    def test_drain_after_writer_release_before_delayed_ack(self):
        self.exercise("ack")

    def test_drain_after_writer_release_with_missing_terminal_stays_unknown(self):
        self.exercise("lost")

    def test_force_precedes_drain_witness(self):
        self.exercise("force")

    def test_untrusted_exception_text_cannot_prove_zero(self):
        self.exercise("forged")

    def test_typed_exception_without_owner_marker_cannot_prove_zero(self):
        self.exercise("forged_typed")

    def test_foreign_request_witness_cannot_prove_zero(self):
        self.exercise("wrong_witness")


class ActualPipeDrain(AsyncCase):
    def test_bound_ready_pipe_never_receives_generation_release_token_after_drain(self):
        import io
        import threading
        from pisces_h01.codec import parse
        from pisces_h01.continuity.providers import secure_http as wire
        from pisces_h01.continuity.providers.tariff import quoted

        async def run(j,tid,g,p):
            sink=io.BytesIO()
            ready=asyncio.Event()
            resume=threading.Event()
            loop=asyncio.get_running_loop()

            class HeldReady:
                incoming=None
                def read(self,n):
                    if self.incoming is None:
                        staged=io.BytesIO(sink.getvalue())
                        tag,raw=wire.read(staged)
                        self.assert_tag=(tag,parse(raw)["unit"])
                        loop.call_soon_threadsafe(ready.set)
                        if not resume.wait(5):
                            raise RuntimeError("test barrier timed out")
                        self.incoming=io.BytesIO(wire.encode(b"R",self.assert_tag[1].encode()))
                    return self.incoming.read(n)

            source=HeldReady()
            pipe=wire.Pipe(source,sink,g.grant,live=False)
            g.providers["deepseek"]=DeepSeek(p.profile,pipe)
            query=g.enqueue(invoke(tid))
            await asyncio.wait_for(ready.wait(),5)
            self.assertFalse(g.active.presented)
            try:
                await g.drain()
            finally:
                resume.set()
            result=await asyncio.wait_for(query,5)
            captured=io.BytesIO(sink.getvalue())
            tag,raw=wire.read(captured)
            self.assertEqual(tag,b"M")
            self.assertEqual(parse(raw)["unit"],result.id)
            self.assertEqual(wire.read(captured)[0],b"B")
            # M/B staged locally, R simulated worker ready. No S means the
            # credential worker cannot make its bound POST. No real worker
            # or credential is started in this offline fixture.
            self.assertEqual(captured.read(),b"")
            self.assertEqual(result.receipt.reason,"changed_before_send")
            self.assertEqual(result.receipt.calls,0)
            self.assertEqual(j.get("unit",result.id).data["accounting"],"withdrawn")
            self.assertFalse(needs_reconciliation(j))
            self.assertEqual(pipe.units,1)
            self.assertEqual(g.ledger.remaining(),g.grant.calls-1)
            self.assertEqual(replay(self.control).checksum(),j.checksum())

        self.drive(run,profile=quoted("deepseek-flash","tools",3,cap=1000000,
                                      buffer_seconds=450),calls=3,receive=4096)


class DelegatedDrain(AsyncCase):
    def exercise(self,stage):
        async def run(j,tid,g,p):
            b=g.grant.backends["deepseek"]
            service=HeldWriter(stage)
            provider=DeepSeek(b,service)
            # Exact existing mixed-route signed runtime anchor.
            j.emit("focus.arbitration",[change("runtime",g.grant.id,None,
                   dict(subject=tid,flash_exploration=tid,epoch=j.epoch,started=1,
                        ended=0,lease=1,state="admitted",schema="pisces.period/2"))])
            a,bport=await asyncio.gather(*(Port.connect(s) for s in socket.socketpair()))
            class DelayedRemote(Remote):
                async def run(self,packet,activity):
                    if stage=="before_submit":
                        service.ready.set()
                        await asyncio.wait_for(service.resume.wait(),5)
                    return await super().run(packet,activity)
            remote=DelayedRemote(a,b)
            remote.gate=g
            remote.listener=asyncio.create_task(remote.listen())
            g.providers["deepseek"]=remote
            # A synthetic prior reservation bound to the same request, with
            # genuine socket submit, outer run_one, metering, terminal proof
            # and local ledger. The full managed owner bootstrap is separate.
            records={}
            path=self.home/"synthetic-outer"
            path.mkdir()
            def record(k,v):
                with (path/k).open("x") as f:
                    f.write(canonical(v))
                records[k]=v
            outer=Authority.__new__(Authority)
            outer.p=SimpleNamespace(used=1,record=record,path=path,control=path,cause=lambda:"")
            outer.port,outer.controls,outer.grant=bport,g.controls,g.grant
            outer.providers={"deepseek":provider}
            outer.active=outer.operation=None
            outer.totals=[]
            outer.tokens=None
            outer.hold=g.grant.flash_paid_micro+b.price(b.max_input,b.max_output)
            original_hold=outer.hold
            outer.flash_withdrawn=0
            outer.draining=False
            outer.mail=None
            outer.observer=SimpleNamespace(enabled=False)

            async def mirror(packet):
                self.assertEqual(packet.envelope["provider"],"deepseek")
                outer.active=Outgoing(outer,packet)
                return {"outer":{"ordinal":1,"request":packet.envelope["request"]}}

            async def serve():
                frame=await asyncio.wait_for(bport.read(),5)
                self.assertEqual(frame["op"],"withdraw" if stage=="before_submit" else "submit")
                self.assertEqual(frame["request"],outer.active.e["request"])
                if stage=="before_submit":
                    await outer.withdraw(frame)
                else:
                    await outer.run_one(outer.active)

            g.mirror=mirror
            serving=asyncio.create_task(serve())
            query=g.enqueue(invoke(tid))
            try:
                await asyncio.wait_for(service.ready.wait(),5)
                self.assertFalse(outer.active.presented or g.active.presented)
                (path/"drain").write_text("")
                await outer.control()
                self.assertTrue(outer.draining)
                await asyncio.wait_for(g.drain_requested.wait(),5)
                service.resume.set()
                result=await asyncio.wait_for(query,5)
                await serving
                u=j.get("unit",result.id).data
                self.assertEqual(hashed(records["receipt-001"]),outer.totals[0])
                self.assertEqual(records["receipt-001"],u["receipt"])
                if stage in ("pre","before_submit"):
                    self.assertEqual(len(service.calls),0,(result.state,len(service.calls)))
                    self.assertEqual(u["accounting"],"withdrawn")
                    self.assertEqual(result.receipt.reason,"changed_before_send")
                    self.assertEqual(result.receipt.calls,0)
                    self.assertEqual(outer.hold,g.grant.flash_paid_micro)
                    self.assertEqual(outer.flash_withdrawn,1)
                    self.assertFalse(needs_reconciliation(j))
                elif stage=="ack":
                    self.assertEqual(len(service.calls),1)
                    self.assertEqual(u["accounting"],"known")
                    self.assertEqual(outer.flash_withdrawn,0)
                    self.assertGreater(outer.hold,g.grant.flash_paid_micro)
                    self.assertFalse(needs_reconciliation(j))
                else:
                    self.assertEqual(len(service.calls),1)
                    self.assertEqual(u["state"],"unknown")
                    self.assertEqual(outer.hold,original_hold)
                    self.assertEqual(outer.flash_withdrawn,0)
                    self.assertTrue(needs_reconciliation(j))
                self.assertFalse(outer.active)
                self.assertEqual(g.ledger.remaining(),g.grant.calls-1)
                self.assertEqual(replay(self.control).checksum(),j.checksum())
            finally:
                if not serving.done():
                    serving.cancel()
                    await asyncio.gather(serving,return_exceptions=True)
                await remote.close()
                await asyncio.gather(a.close(),bport.close())

        self.drive(run,calls=4,receive=4096,paired_dm=True,policy_version=MIXED,
                   flash_paid_micro=0,extra=(Provider(companion(4,"synthetic",money=True)),))

    def test_controller_drains_before_socket_submit_uses_outer_withdrawal(self):
        self.exercise("before_submit")

    def test_outer_drains_before_actual_writer_release(self):
        self.exercise("pre")

    def test_outer_drains_after_actual_writer_release_before_delayed_ack(self):
        self.exercise("ack")

    def test_outer_keeps_hold_when_released_work_loses_terminal(self):
        self.exercise("lost")

    def test_outer_cannot_release_money_on_forged_or_wrong_generation_receipt(self):
        from dataclasses import replace

        async def run(j,tid,g,p):
            j.emit("focus.arbitration",[change("runtime",g.grant.id,None,
                   dict(subject=tid,flash_exploration=tid,epoch=j.epoch,started=1,
                        ended=0,lease=1,state="admitted",schema="pisces.period/2"))])
            inv=invoke(tid)
            packet,_=g.compiler.compile(inv,g.sessions.bind(inv),uuid4(),g.ledger.remaining())
            b=g.grant.backends["deepseek"]
            for stage in ("no_witness","wrong_generation"):
                outer=Authority.__new__(Authority)
                records={}
                outer.p=SimpleNamespace(used=1,record=lambda k,v:records.update({k:v}))
                outer.controls,outer.grant=g.controls,g.grant
                outer.totals=[]
                outer.tokens=None
                outer.hold=b.price(b.max_input,b.max_output)
                outer.flash_withdrawn=0
                outer.draining=True
                outer.mail=None
                outer.observer=SimpleNamespace(enabled=False)
                original_hold=outer.hold

                async def forged(packet,item):
                    if stage=="wrong_generation":
                        with self.assertRaises(GenerationDrain):
                            generation_release(item)
                    receipt=bound_receipt(packet,"rejected",reason="changed_before_send",
                                          activity=None,usage=None,calls=0)
                    return (replace(receipt,generation=receipt.generation+1)
                            if stage=="wrong_generation" else receipt)

                provider=SimpleNamespace(profile=b,run=forged)
                outer.providers={"deepseek":provider}
                item=outer.active=Outgoing(outer,packet)
                with self.assertRaisesRegex(Rejected,"withdrawal_denied"):
                    await outer.run_one(item)
                self.assertFalse(records or outer.totals or outer.flash_withdrawn)
                self.assertEqual(outer.hold,original_hold)

        self.drive(run,calls=4,receive=4096,paired_dm=True,policy_version=MIXED,
                   flash_paid_micro=0,extra=(Provider(companion(4,"synthetic",money=True)),))
