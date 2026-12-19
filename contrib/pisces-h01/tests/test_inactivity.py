"""Two clocks and a safe checkpoint before spending. No live credentials or model calls."""
import io
from pathlib import Path
import runpy
import signal
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from native import BASE
from pisces_h01 import codex_rpc as rpc,limits,native_model
from pisces_h01.codec import canonical,Rejected
from sandbox import focus,night_review,telemetry,vault,wake


class Clocks(unittest.TestCase):
    def test_T09_T11_only_real_progress_for_matching_turn_resets_idle(self):
        now=[.0]
        timers=[]
        c=rpc.IdleClock(300,1000_000,clock=lambda:now[0],timer=lambda t,n:timers.append(n))
        target={"threadId":"a","turnId":"x","delta":"1"}
        c.arm()
        for at,method,data,n in (
                (100,"item/agentMessage/delta",{**target,"delta":""},None),
                (200,"item/agentMessage/delta",{**target,"turnId":"other"},None),
                (250,"item/reasoning/textDelta",{**target,"threadId":"other"},None),
                (260,"thread/status/changed",target,None),
                (265,"turn/started",target,None),
                (280,"error",{**target,"willRetry":True},None),
                (285,"thread/tokenUsage/updated",target,0)):
            now[0]=at
            c.note(method,data,"a","x",n)
        self.assertEqual((c.last,c.events,timers),(0,0,[300]))
        now[0]=299
        c.note("item/agentMessage/delta",target,"a","x")
        now[0]=550
        c.note("thread/tokenUsage/updated",target,"a","x",1)
        now[0]=778
        c.note("thread/tokenUsage/updated",target,"a","x",1)
        self.assertEqual((c.events,c.last),(2,550))
        now[0]=850
        with self.assertRaisesRegex(rpc.ProtocolError,"idle_timeout"):
            c.note("item/agentMessage/delta",target,"a","x")
        self.assertEqual(c.events,2)
        now[0]=0
        c=rpc.IdleClock(300,600000,clock=lambda:now[0],timer=lambda t,n:timers.append(n))
        for at in (100,250,455,599):
            now[0]=at
            c.note("item/reasoning/summaryTextDelta",target,"a","x")
        self.assertEqual(timers[-1],1)
        now[0]=600
        with self.assertRaisesRegex(rpc.ProtocolError,"window_deadline"):
            c.arm()
        self.assertNotIn("delta",vars(c))
        self.assertEqual(limits.exit_for("provider_window_deadline"),"time_margin")
        self.assertEqual(limits.exit_for("provider_idle_timeout"),"incomplete")

    def test_T09_T11_actual_idle_signal_noise_progress_and_absolute_stop(self):
        worker=runpy.run_path(str(BASE/"deploy/chatgpt-probe"))["provider"]
        sys_prompt=(BASE/"thinkers/monolith/shellm.md").read_text().rstrip("\n")
        saved=signal.getsignal(signal.SIGALRM)
        output=[]
        with tempfile.TemporaryDirectory() as tmp:
            for style,wall in (("progress",6),("noise",6),("quiet",6),("progress",1.25)):
                env=dict(PATH="/usr/bin:/bin",HOME=tmp,CODEX_HOME=tmp,LANG="C.UTF-8",H01_TEST_STREAM=style)
                local=dict(client_env=lambda *_:env,CLI=BASE/"tests/offline-codex",status=lambda _:True)
                prompt=dict(system=sys_prompt,max_output=10000,messages=[dict(role="user",content="Synthetic")])
                payload=canonical(dict(pin=native_model.SIMULATED,block=prompt,wake_turns=3,shared=True,
                                       effort="max",timeout=1,deadline=int(1000*(time.monotonic()+wall)))).encode()
                with patch.object(sys,"stdin",SimpleNamespace(buffer=io.BytesIO(payload))), \
                     patch.dict(worker.__globals__,emit=output.append):
                    worker("native",local)
                self.assertEqual(signal.getsignal(signal.SIGALRM),saved)
                self.assertEqual(signal.getitimer(signal.ITIMER_REAL)[0],0)
        self.assertEqual([r.get("category") for r in output],[None,"idle_timeout","idle_timeout","window_deadline"])
        self.assertEqual(output[0]["progress_events"],5)
        self.assertEqual(output[1]["progress_events"],0)
        self.assertEqual(output[2]["progress_events"],0)
        self.assertGreater(output[3]["progress_events"],0)
        self.assertTrue(all(not r["ok"] and "reply" not in r and r["turns"]==1 for r in output[1:]))

    def test_T09_T12_long_worker_envelopes_only_with_bound_window(self):
        start=3000
        deadline=limits.window_deadline(start,10800)
        self.assertEqual(limits.span(deadline,start),10710)
        with self.assertRaises(Rejected):
            limits.span(deadline,start+10710)
        unit=runpy.run_path(str(BASE/"admin/headlong-h01-chatgpt"))["service"]
        for args in (("ph01-net","route","model-route"),("ph01-codex","provider","native")):
            out=unit(*args,endpoint_file=Path("/run/synthetic"),worker_seconds=300,window_seconds=640)
            self.assertIn("RuntimeMaxSec="+str(677 if args[1]=="provider" else 697),out)
            self.assertIn("NoNewPrivileges=yes",out)
        for sec in (0,-10,True,10801):
            with self.assertRaises(ValueError):
                unit("ph01-codex","provider","native",worker_seconds=300,window_seconds=sec)
        for mode,action in (("route","route"),("provider","turn"),("provider","catalog")):
            with self.assertRaises(ValueError):
                unit("ph01-codex",mode,action,endpoint_file=Path("/run/synthetic"),window_seconds=640)
        sample=dict(response="work",usage=dict(in_tok=1,out_tok=200,think_tok=184),
                    observed=dict(effort="max",request_ms=401000))
        native_model.decode(sample,10000,operator=True,shared=True,span=450)
        for opts in (dict(shared=True,span=400),dict(shared=False,span=500),dict(shared=True,span=10801)):
            with self.assertRaises(Rejected):
                native_model.decode(sample,10000,operator=True,**opts)
        records=[dict(checkpoint=1,state="follow",session={"seconds_left":600},reserved=1,**sample["usage"])]
        rows=[dict(h01_request_ms=401000,h01_effort="max",run_id="r",**sample["usage"])]
        record=telemetry.measure(records[0],[],rows,{"r"})
        telemetry.checked([record],records)
        with self.assertRaises(Rejected):
            telemetry.checked([record],[dict(records[0],session={"seconds_left":400})])
        with self.assertRaises(Rejected):
            wake.check_boundary(dict(effort="max",reason="window_margin",worker_seconds=300,
                elapsed_ms=1200,max_output=10000,quiet_ms=0,progress_events=4),False,0)

    def test_T02_T08_T09_T11_late_block_yields_before_real_adapter_reservation(self):
        # Reproduce the old last-30-second situation with only a synthetic
        # clock. Everything else runs through the actual native feedback path.
        app=runpy.run_path(str(BASE/"deploy/chatgpt-session"))
        invoke=app["turn"]
        wake_cmd=runpy.run_path(str(BASE/"deploy/pisces-wake"))["wake"]
        def code(p):
            return app if Path(p).name=="chatgpt-session" else runpy.run_path(str(p))
        now=[5000.]
        seen=[]
        with tempfile.TemporaryDirectory() as tmp:
            slot=str(Path(tmp)/"sample")
            subprocess.run([BASE/"deploy/pisces-night","--offline",slot,"--once"],input=b"A blank page.",
                           capture_output=True,timeout=100,check=True)
            with vault.locked(slot,native_model.SIMULATED) as (base,info):
                clock=lambda:now[0]
                with patch.object(limits,"operator",return_value=limits.Limits(
                        shared_max_output=10000,shared_timeout=300,shared_seconds=480)):
                    period=focus.Period(slot,base,info,real=False,clock=clock,elapsed=clock)
                def first(auth,options,prompt):
                    self.assertIsNone(auth)
                    self.assertEqual(options["wake_turns"],180)
                    seen.append(options["worker_seconds"])
                    result=invoke(auth,options,prompt)
                    now[0]+=330
                    return result
                with patch.dict(wake_cmd.__globals__,runpy=SimpleNamespace(run_path=code)), \
                     patch.dict(app["launch"].__globals__,turn=first):
                    state=period.run(wake_cmd)
                self.assertEqual(seen,[300])
                self.assertEqual(state["closed"]["reason"],"time_margin")
                self.assertFalse(state["active"] or state["pending"] or state["issue"])
                self.assertEqual(state["last"]["boundary"]["reason"],"window_margin")
                self.assertFalse(state["last"]["complete"])
                self.assertEqual((state["reserved"],state["totals"]["calls"],state["totals"]["unmetered"]),(1,1,0))
                self.assertEqual(state["last"]["activities"]["shell-output"],1)
                self.assertEqual(state["last"]["activities"]["final"],0)
                self.assertTrue(night_review.review(slot,True,measured=True)["verified"])
                self.assertEqual(vault.generation(base/"checkpoints"),2)

    def test_T02_T09_T11_real_stall_seals_previous_block_without_retry(self):
        app=runpy.run_path(str(BASE/"deploy/chatgpt-session"))
        worker=runpy.run_path(str(BASE/"deploy/chatgpt-probe"))["provider"]
        invoke=app["turn"]
        wake_cmd=runpy.run_path(str(BASE/"deploy/pisces-wake"))["wake"]
        def code(p):
            return app if Path(p).name=="chatgpt-session" else runpy.run_path(str(p))
        seen=[]
        with tempfile.TemporaryDirectory() as tmp:
            slot=str(Path(tmp)/"sample")
            subprocess.run([BASE/"deploy/pisces-night","--offline",slot,"--once"],input=b"A quiet afternoon.",
                           capture_output=True,timeout=100,check=True)
            with vault.locked(slot,native_model.SIMULATED) as (base,info):
                with patch.object(limits,"operator",return_value=limits.Limits(shared_timeout=1)):
                    period=focus.Period(slot,base,info,real=False)
                def stall(auth,options,prompt):
                    self.assertIsNone(auth)
                    seen.append(options["worker_seconds"])
                    if len(seen)==1:
                        return invoke(auth,options,prompt)
                    data=canonical(dict(pin=native_model.SIMULATED,block=prompt,wake_turns=options["wake_turns"],
                               shared=True,effort="max",timeout=options["worker_seconds"],
                               deadline=options["deadline"])).encode()
                    env=dict(PATH="/usr/bin:/bin",HOME=tmp,CODEX_HOME=tmp,LANG="C.UTF-8",H01_TEST_STREAM="noise")
                    local=dict(client_env=lambda *_:env,CLI=BASE/"tests/offline-codex",status=lambda _:True)
                    out=[]
                    with patch.object(sys,"stdin",SimpleNamespace(buffer=io.BytesIO(data))), \
                            patch.dict(worker.__globals__,emit=out.append):
                        worker("native",local)
                    refusal,=out
                    # Exercise the real provider refusal handling after the
                    # unprivileged fixture has triggered the kernel timer.
                    self.assertEqual(refusal["category"],"idle_timeout")
                    def respond(*a,**kw):
                        self.assertEqual(kw["deadline"],options["deadline"])
                        return refusal,None
                    options["invoke"]=respond
                    return invoke(dict(pin=native_model.SIMULATED),options,prompt)
                with patch.dict(wake_cmd.__globals__,runpy=SimpleNamespace(run_path=code)), \
                        patch.dict(app["launch"].__globals__,turn=stall):
                    state=period.run(wake_cmd)
                self.assertEqual(seen,[1,1])
                self.assertEqual(state["closed"]["reason"],"incomplete")
                receipt=state["last"]["boundary"]
                self.assertEqual(receipt["reason"],"provider_idle_timeout")
                self.assertEqual(receipt["progress_events"],0)
                self.assertGreaterEqual(receipt["quiet_ms"],1000)
                self.assertFalse(state["issue"] or state["pending"] or state["active"])
                self.assertEqual((state["reserved"],state["totals"]["calls"],state["totals"]["unmetered"]),(2,2,1))
                self.assertEqual(state["last"]["activities"]["shell-output"],1)
                self.assertEqual(state["last"]["activities"]["final"],0)
                self.assertTrue(night_review.review(slot,True,measured=True)["verified"])
                self.assertEqual(vault.generation(base/"checkpoints"),2)
