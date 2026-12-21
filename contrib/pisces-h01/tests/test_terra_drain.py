"""Offline Terra generation permission: actual adapter code, simulated pipe only."""
import asyncio
from types import SimpleNamespace
from unittest.mock import patch

from continuity_fixture import AsyncCase, invoke
from native import BASE
from pisces_h01.codec import canonical
from pisces_h01.continuity.cognitiond import needs_reconciliation
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.providers import compat
from pisces_h01.continuity.providers.app_rpc import AppRPC
from pisces_h01.continuity.providers.codex_session import Codex, Conversation


class Pipe:
    def __init__(self):
        self.writes=[]
        self.ready=asyncio.Event()
        self.returncode=None
        self.stdin=self
        self.stdout=asyncio.StreamReader()
    def write(self,raw):
        self.writes.append(raw)
        self.ready.set()
    async def drain(self):
        pass
    def close(self):
        pass
    def terminate(self):
        self.returncode=0
        self.stdout.feed_eof()
    async def wait(self):
        return self.returncode
    def kill(self):
        self.terminate()


class TerraDrain(AsyncCase):
    def check_withdrawal(self,j,g,result,pipe):
        self.assertEqual(len(pipe.writes),0)
        self.assertEqual(result.receipt.reason,"changed_before_send")
        self.assertEqual(result.receipt.calls,0)
        self.assertEqual(j.get("unit",result.id).data["accounting"],"withdrawn")
        self.assertFalse(needs_reconciliation(j) or g.ledger.pending())
        self.assertEqual(g.ledger.remaining(),g.grant.calls-1)
        self.assertEqual(replay(self.control).checksum(),j.checksum())

    def test_ephemeral_owner_drain_before_worker_frame(self):
        async def run(j,t,g,p):
            pipe=Pipe()
            ready,resume=asyncio.Event(),asyncio.Event()
            provider=compat.Ephemeral(g.grant,{},None)
            provider.command=lambda *args:["synthetic"]
            async def launch(*args,**kwargs):
                ready.set()
                await resume.wait()
                # Old code will hand the entire bound frame to the worker.
                # Feed EOF so that it settles deterministically without a worker.
                pipe.stdout.feed_eof()
                return pipe
            g.providers["codex"]=provider
            inv=invoke(t)
            inv.native["system"]=(BASE/"thinkers/continuous/shellm.md").read_text().rstrip("\n")
            with patch.object(compat.asyncio,"create_subprocess_exec",launch):
                query=g.enqueue(inv)
                await asyncio.wait_for(ready.wait(),5)
                await g.drain()
                resume.set()
                result=await asyncio.wait_for(query,5)
            self.check_withdrawal(j,g,result,pipe)
        self.drive(run)

    def test_app_rpc_owner_drain_before_actual_turn_start(self):
        async def run(j,t,g,p):
            pipe=Pipe()
            rpc=AppRPC(pipe)
            async def close_launcher():
                pass
            provider=Codex(p.profile,SimpleNamespace(external=False,close=close_launcher))
            provider.rpc=rpc
            provider.levels=["max"]
            async def connect():
                return rpc
            async def opened(*args):
                return Conversation("synthetic-thread","scope",9999999999),"fresh"
            provider.connect=connect
            provider.open=opened
            g.providers["codex"]=provider
            # The actual AppRPC.write lock delays the check/actual write,
            # after adapter has validated and selected the turn.
            await rpc.write.acquire()
            query=g.enqueue(invoke(t))
            async def selected():
                while not provider.current:
                    await asyncio.sleep(.001)
            await asyncio.wait_for(selected(),5)
            await g.drain()
            rpc.write.release()
            # Old code writes before awaiting provider ACK. Close its
            # fake reader after release so it can settle unknown.
            if not query.done():
                try:
                    await asyncio.wait_for(pipe.ready.wait(),.25)
                except TimeoutError:
                    pass
                if pipe.writes:
                    pipe.stdout.feed_eof()
            result=await asyncio.wait_for(query,5)
            self.check_withdrawal(j,g,result,pipe)
        self.drive(run,profile=Backend("codex","gpt-offline-terra","codex_session",15,
                                      ("synthetic",),max_output=10000,checkpoint_seconds=300))

    def outer_ephemeral(self,before_submit):
        import socket
        from pisces_h01.codec import hashed
        from pisces_h01.continuity.policy import TERRA_HOLD
        from sandbox.period_channel import Authority, Outgoing, Port, Remote

        async def run(j,t,g,p):
            pipe=Pipe()
            ready,resume=asyncio.Event(),asyncio.Event()
            provider=compat.Ephemeral(g.grant,{},None)
            provider.command=lambda *args:["synthetic"]
            async def launch(*args,**kwargs):
                ready.set()
                await resume.wait()
                pipe.stdout.feed_eof()
                return pipe
            a,b=await asyncio.gather(*(Port.connect(s) for s in socket.socketpair()))
            class HeldRemote(Remote):
                async def run(self,packet,activity):
                    if before_submit:
                        ready.set()
                        await resume.wait()
                    return await super().run(packet,activity)
            remote=HeldRemote(a,p.profile)
            remote.gate=g
            remote.listener=asyncio.create_task(remote.listen())
            g.providers["codex"]=remote
            path=self.home/"terra-outer"
            path.mkdir()
            records={}
            outer=Authority.__new__(Authority)
            outer.p=SimpleNamespace(used=1,record=lambda k,v:records.update({k:v}),
                                    path=path,control=path,cause=lambda:"")
            outer.port,outer.controls,outer.grant=b,g.controls,g.grant
            outer.providers={"codex":provider}
            outer.active=outer.operation=None
            outer.totals=[]
            outer.tokens=TERRA_HOLD
            outer.draining=False
            outer.mail=None
            outer.observer=SimpleNamespace(enabled=False)
            async def mirror(packet):
                outer.active=Outgoing(outer,packet)
                return {"outer":{"ordinal":1,"request":packet.envelope["request"]}}
            async def serve():
                row=await b.read()
                self.assertEqual(row["op"],"withdraw" if before_submit else "submit")
                self.assertEqual(row["request"],outer.active.e["request"])
                if before_submit:
                    await outer.withdraw(row)
                else:
                    await outer.run_one(outer.active)
            g.mirror=mirror
            inv=invoke(t)
            inv.native["system"]=(BASE/"thinkers/continuous/shellm.md").read_text().rstrip("\n")
            with patch.object(compat.asyncio,"create_subprocess_exec",launch):
                serving=asyncio.create_task(serve())
                query=g.enqueue(inv)
                try:
                    await asyncio.wait_for(ready.wait(),5)
                    (path/"drain").write_text("")
                    await outer.control()
                    await asyncio.wait_for(g.drain_requested.wait(),5)
                    resume.set()
                    result=await asyncio.wait_for(query,5)
                    await serving
                    self.check_withdrawal(j,g,result,pipe)
                    self.assertEqual(outer.tokens,0)
                    self.assertEqual(outer.totals,[hashed(records["receipt-001"])])
                    self.assertEqual(records["receipt-001"],j.get("unit",result.id).data["receipt"])
                finally:
                    serving.cancel()
                    await asyncio.gather(serving,return_exceptions=True)
                    await remote.close()
                    await asyncio.gather(a.close(),b.close())
        self.drive(run)

    def test_outer_ephemeral_drain_proves_exact_no_worker_release(self):
        self.outer_ephemeral(False)

    def test_outer_ephemeral_drain_before_submit_receives_withdrawal_proof(self):
        self.outer_ephemeral(True)

    def test_ephemeral_released_late_ack_not_zero_accounting(self):
        from pisces_h01.codec import hashed, parse
        async def run(j,t,g,p):
            pipe=Pipe()
            provider=compat.Ephemeral(g.grant,{},None)
            provider.command=lambda *args:["synthetic"]
            async def launch(*args,**kwargs):
                return pipe
            g.providers["codex"]=provider
            inv=invoke(t)
            inv.native["system"]=(BASE/"thinkers/continuous/shellm.md").read_text().rstrip("\n")
            with patch.object(compat.asyncio,"create_subprocess_exec",launch):
                query=g.enqueue(inv)
                await asyncio.wait_for(pipe.ready.wait(),5)
                raw=parse(pipe.writes[0])
                e=raw["envelope"]
                self.assertFalse(g.active.presented)
                await g.drain()
                binding={k:e[k] for k in ("request","epoch","grant")}
                for row in (
                    dict(op="present",digest=hashed("actual writer handoff")),
                    dict(op="terminal",state="rejected",response=None,
                         usage=dict(in_tok=13,out_tok=5),reason="idle_timeout",
                         remote_end=True,effort="max",retries=0,submitted=1,turn=hashed("turn")),
                ):
                    pipe.stdout.feed_data((canonical(dict(binding,**row))+"\n").encode())
                pipe.stdout.feed_eof()
                pipe.returncode=0
                result=await asyncio.wait_for(query,5)
                self.assertEqual(len(pipe.writes),1)
                self.assertEqual(result.receipt.reason,"idle_timeout")
                self.assertIsNone(result.receipt.calls)
                self.assertEqual(j.get("unit",result.id).data["accounting"],"known")
                self.assertFalse(needs_reconciliation(j))
        self.drive(run)

    def test_app_rpc_released_without_ack_stays_unknown(self):
        async def run(j,t,g,p):
            pipe=Pipe()
            rpc=AppRPC(pipe)
            async def close_launcher():
                pass
            provider=Codex(p.profile,SimpleNamespace(external=False,close=close_launcher))
            provider.rpc=rpc
            provider.levels=["max"]
            async def connect():
                return rpc
            async def opened(*args):
                return Conversation("synthetic-thread","scope",9999999999),"fresh"
            provider.connect=connect
            provider.open=opened
            g.providers["codex"]=provider
            query=g.enqueue(invoke(t))
            await asyncio.wait_for(pipe.ready.wait(),5)
            await g.drain()
            pipe.stdout.feed_eof()
            result=await asyncio.wait_for(query,5)
            self.assertEqual(len(pipe.writes),1)
            self.assertEqual(result.state,"unknown")
            self.assertIsNone(result.receipt.calls)
            self.assertTrue(needs_reconciliation(j))
            self.assertIn(result.id,g.ledger.pending())
        self.drive(run,profile=Backend("codex","gpt-offline-terra","codex_session",15,
                                      ("synthetic",),max_output=10000,checkpoint_seconds=300))

    def test_outer_cannot_release_terra_hold_from_forged_receipt(self):
        from dataclasses import replace
        from pisces_h01.codec import Rejected
        from pisces_h01.continuity.journal import uuid4
        from pisces_h01.continuity.ledger import GenerationDrain,bound_receipt,generation_release
        from pisces_h01.continuity.policy import TERRA_HOLD
        from sandbox.period_channel import Authority,Outgoing
        async def run(j,t,g,p):
            inv=invoke(t)
            packet,_=g.compiler.compile(inv,g.sessions.bind(inv),uuid4(),g.ledger.remaining())
            for stage in ("no_witness","wrong_generation"):
                records={}
                outer=Authority.__new__(Authority)
                outer.p=SimpleNamespace(used=1,record=lambda k,v:records.update({k:v}))
                outer.controls,outer.grant=g.controls,g.grant
                outer.tokens=TERRA_HOLD
                outer.draining=True
                outer.totals=[]
                async def forged(packet,item):
                    if stage=="wrong_generation":
                        with self.assertRaises(GenerationDrain):
                            generation_release(item)
                    rec=bound_receipt(packet,"rejected",reason="changed_before_send",
                                      activity=None,usage=None,calls=0)
                    return replace(rec,generation=rec.generation+1) if stage=="wrong_generation" else rec
                outer.providers={"codex":SimpleNamespace(profile=p.profile,run=forged)}
                item=outer.active=Outgoing(outer,packet)
                with self.assertRaisesRegex(Rejected,"withdrawal_denied"):
                    await outer.run_one(item)
                self.assertEqual(outer.tokens,TERRA_HOLD)
                self.assertFalse(records or outer.totals)
        self.drive(run)
