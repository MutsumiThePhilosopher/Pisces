"""Protocol fixtures only. An enabled session requires a separate live capability probe."""
import asyncio
from dataclasses import replace
from pathlib import Path
import json
import secrets
import tempfile

from continuity_fixture import AsyncCase, invoke, message
from pisces_h01.codec import Rejected, canonical
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.providers.codex_session import Codex
from pisces_h01.continuity.sessions import session_key


class Local:
    external=False
    def __init__(self, home):
        self.work=Path(tempfile.mkdtemp(dir=home))
        self.cwd=str(self.work)
        self.mode("pass")

    def mode(self, value):
        (self.work/"state").write_text(value)

    def calls(self, name):
        return [r["params"] for line in (self.work/"requests").read_text().splitlines()
                if (r:=json.loads(line))["method"]==name]

    async def start(self,flags,limit):
        return await asyncio.create_subprocess_exec(str(Path(__file__).with_name("offline-app").resolve()),
            *flags, cwd=self.cwd,env={"PATH":"/usr/bin:/bin"},stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,limit=limit)

    async def close(self):
        pass


class App(AsyncCase):
    def run_app(self,fn,mode="pass",persistent=True,**kwargs):
        async def exercise(j,tid,g,p):
            a = g.providers["codex"]=Codex(p.profile,Local(self.home))
            a.launcher.mode(mode)
            await fn(j,tid,g,a)
        b=Backend("codex","gpt-offline-terra","codex_session" if persistent else "codex_ephemeral",
                  15,("synthetic",),max_output=10000,checkpoint_seconds=300 if persistent else 0)
        # A deliberately lost terminal blocks the entire identity. Never reset
        # the ledger to make the next independent fault injection pass.
        case=AsyncCase()
        case.setUp()
        try:
            case.drive(exercise,profile=b,steering=True,**kwargs)
        finally:
            case.doCleanups()

    async def begin(self,g,a,tid):
        task=g.enqueue(invoke(tid))
        async def active():
            while not (g.active and g.active.presented and a.current and
                       list(a.current.values())[0].active and g.active.progress_count):
                if task.done():
                    self.fail(str(task.result()))
                await asyncio.sleep(.01)
        await asyncio.wait_for(active(),10)
        self.assertEqual(g.active.progress_count,1)
        self.assertEqual(a.rpc.foreign,1)
        return task

    def test_G01_G07_effective_not_requested_tools_and_effort(self):
        async def check(j,tid,g,a):
            for mode,why in (("exec","effective_tools_unproven"),("mcp","unexpected_mcp"),
                             ("no_max","effort_unsupported")):
                a.launcher.mode(mode)
                r=await g.submit(invoke(tid))
                self.assertEqual((r.usable,r.receipt.reason),(False,why))
                self.assertFalse(a.launcher.calls("turn/start"))
            self.assertEqual(g.ledger.remaining(),12)
        self.run_app(check)

    def test_G02_M11_delta_resume_verified_history_meter(self):
        async def check(j,tid,g,a):
            marker=secrets.token_hex(9)
            prompt=invoke(tid,body=marker)
            one=await g.submit(prompt)
            self.assertTrue(one.usable,one)
            await a.restart()
            two=await g.submit(replace(prompt,native=dict(prompt.native,messages=[
                *prompt.native["messages"],dict(role="assistant",content=one.receipt.response),
                dict(role="user",content="Continue with that distinction.")])))
            self.assertTrue(two.usable,two)
            self.assertIn(marker,two.receipt.response)
            self.assertEqual(a.cap["resume"],"probed")
            self.assertEqual(len(a.launcher.calls("thread/start")),1)
            self.assertEqual(len(a.launcher.calls("thread/resume")),1)
            start,continuation=a.launcher.calls("turn/start")
            self.assertEqual(start["threadId"],continuation["threadId"])
            self.assertEqual(continuation["effort"],"max")
            part=json.loads(continuation["input"][0]["text"])
            self.assertGreater(part["after"],0)
            self.assertEqual(part["input"][0]["role"],"assistant")
            self.assertEqual(two.receipt.protocol["input_kind"],"delta")
            self.assertEqual(one.receipt.usage,two.receipt.usage)
            self.assertEqual(g.ledger.report()["providers"]["codex"]["known"],
                             dict(in_tok=502,out_tok=238,think_tok=146,cached=58))
            s=j.get("session",session_key(tid,"monolith")).data
            self.assertEqual(s["checkpoint"]["turns"],2)
            self.assertNotIn(marker,canonical(s))
            self.assertNotIn("simulated opaque",canonical(g.ledger.current()[two.id].data))
            self.assertEqual(two.receipt.effort_basis,"request_ack")
        self.run_app(check)

    def test_G03_random_active_evidence_and_G04_race(self):
        for mode in ("hold","race"):
            async def check(j,tid,g,a):
                request=await self.begin(g,a,tid)
                marker=secrets.token_hex(11)
                obs=message(tid,7,marker)
                await g.inbox.receive(obs)
                result=await g.steer(obs.id)
                outcome=await request
                self.assertTrue(outcome.usable,outcome)
                start=a.launcher.calls("turn/start")[0]
                steer=a.launcher.calls("turn/steer")[0]
                self.assertEqual(steer["expectedTurnId"],outcome.receipt.activity)
                self.assertNotIn(marker,canonical(start))
                self.assertIn(marker,canonical(steer))
                self.assertEqual(result,"accepted" if mode=="hold" else "raced")
                self.assertEqual(marker in outcome.receipt.response,mode=="hold")
                self.assertEqual(obs.id in dict(g.inbox.relevant(tid)),mode=="race")
                a.launcher.mode("pass")
                for i in range(2):
                    await g.submit(invoke(tid))
                    self.assertEqual(marker in canonical(a.launcher.calls("turn/start")[-1]),
                                     i==0 and mode=="race")
            with self.subTest(mode=mode):
                self.run_app(check,mode)

    def test_G04_lost_steer_does_not_blindly_resend(self):
        async def check(j,tid,g,a):
            request=await self.begin(g,a,tid)
            marker=secrets.token_hex(11)
            obs=message(tid,13,marker)
            await g.inbox.receive(obs)
            self.assertEqual(await g.steer(obs.id),"unknown")
            outcome=await request
            self.assertEqual(outcome.state,"completed")
            with self.assertRaisesRegex(Rejected,"steer_reconciliation_required"):
                await g.submit(invoke(tid))
            self.assertEqual(len(a.launcher.calls("turn/start")),1)
            # Synthetic operator check of the persisted fake service history.
            evidence=(a.launcher.work/"store.json").read_text()
            self.assertIn(marker,evidence)
            from pisces_h01.codec import hashed
            g.inbox.reconcile_steer(tid,obs.id,True,hashed(evidence))
            a.launcher.mode("pass")
            self.assertTrue((await g.submit(invoke(tid))).usable)
            self.assertNotIn(marker,canonical(a.launcher.calls("turn/start")[-1]))
        self.run_app(check,"lost_steer")

    def test_G05_M07_interrupt_ack_late_natural_result_and_disconnect(self):
        for mode,state in [("cancel","unknown"),("late_complete","rejected"),
                           ("lost_interrupt","unknown")]:
            async def check(j,tid,g,a):
                request=await self.begin(g,a,tid)
                await g.control("force")
                self.assertFalse(request.done())
                self.assertEqual(g.control_log[-1][-1],"accepted")
                self.assertEqual(list(g.ledger.pending().values())[0].data["state"],"cancelling")
                r=await request
                self.assertEqual((r.usable,r.state),(False,state))
                self.assertEqual(bool(g.ledger.pending()),mode!="late_complete")
                if mode=="cancel":
                    self.assertTrue(r.receipt.harness_end)
                    self.assertFalse(r.receipt.remote_end)
                    self.assertEqual(r.receipt.state,"cancelled")
                self.assertEqual(g.ledger.remaining(),14)
                self.assertEqual(r.receipt.usage is None,mode=="lost_interrupt")
            with self.subTest(mode=mode):
                self.run_app(check,mode)

    def test_G06_changed_resume_compaction_and_permission(self):
        async def check(j,tid,g,a):
            self.assertTrue((await g.submit(invoke(tid))).usable)
            await a.restart()
            a.launcher.mode("mutated")
            res=await g.submit(invoke(tid))
            self.assertTrue(res.usable,res)
            self.assertEqual(res.receipt.protocol["rollover"],"resume_unverified")
            self.assertEqual(len(a.launcher.calls("thread/start")),2)
            self.assertIn("after",canonical(a.launcher.calls("turn/start")[-1]))
            a.launcher.mode("compact")
            compact=await g.submit(invoke(tid))
            self.assertEqual(compact.receipt.reason,"compacted_during_turn")
            self.assertFalse(compact.usable)
            a.launcher.mode("pass")
            self.assertTrue((await g.submit(invoke(tid))).usable)
            await a.restart()
            a.launcher.mode("escalated")
            r=await g.submit(invoke(tid))
            self.assertFalse(r.usable)
            self.assertEqual(r.receipt.reason,"provider_policy")
            self.assertEqual(len(a.launcher.calls("turn/start")),4)
        self.run_app(check)

    def test_G07_invalid_notifications_and_lost_tail(self):
        for mode in ("retry","permission","reroute","eof","tool","missing"):
            async def check(j,tid,g,a):
                outcome=await g.submit(invoke(tid))
                self.assertFalse(outcome.usable,outcome)
                self.assertEqual(outcome.state,"rejected" if mode=="missing" else "unknown")
                self.assertEqual(len(a.launcher.calls("turn/start")),1)
                if mode!="missing":
                    with self.assertRaisesRegex(Rejected,"reconciliation_required"):
                        await g.submit(invoke(tid))
            with self.subTest(mode=mode):
                self.run_app(check,mode)

    def test_ephemeral_compatibility_never_resumes(self):
        async def check(j,tid,g,a):
            for n in range(2):
                self.assertTrue((await g.submit(invoke(tid))).usable)
                self.assertFalse(a.dialogs)
                self.assertIsNone(a.rpc)
            self.assertFalse(a.launcher.calls("thread/resume"))
            self.assertTrue(all(t["ephemeral"] for t in a.launcher.calls("thread/start")))
        self.run_app(check,persistent=False)
