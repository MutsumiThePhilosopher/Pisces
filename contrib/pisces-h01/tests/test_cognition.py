"""Actual provider inputs, output acceptance, session bounds and legacy receipt validation."""
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import tempfile
from unittest import TestCase
from unittest.mock import patch

from native import BASE, Native
from pisces_h01 import attention, codex_rpc as rpc, limits, native_model as model
from pisces_h01.codec import Rejected, canonical
from pisces_h01.config import Control
from sandbox import focus, profile, vault, wake
from test_provider_probe import client


class Cognition(TestCase):
    def test_T01_T12_live_tree_is_a_transient_versioned_copy(self):
        with tempfile.TemporaryDirectory() as tmp, Native(tmp) as n:
            core=n.id/"thinkers/monolith"
            saved={k:(core/k).read_bytes() for k in ("prompt.md","step","subscriptions.jsonl")}
            c=Control.create(n.home/"private",n.id,n.root,dict(h01_enabled=True))
            profile.install(n,c)
            active=Path(n.env["THINKERS_DIR"])/"monolith"
            self.assertTrue(active.is_relative_to(n.home/"tmp"))
            self.assertEqual(saved["subscriptions.jsonl"],(active/"subscriptions.jsonl").read_bytes())
            self.assertEqual((active/"prompt.md").read_bytes(),(BASE/"thinkers/monolith/prompt.md").read_bytes())
            self.assertTrue(all((core/k).read_bytes()==raw for k,raw in saved.items()))
            (core/"prompt.md").write_text("Personal template")
            with self.assertRaisesRegex(Rejected,"custom_thinker_review"):
                profile.render_tree(n)
            self.assertEqual((core/"prompt.md").read_text(),"Personal template")

    def test_T02_T08_old_and_new_hashed_introductions(self):
        cur=attention.render("7c964567-a8de-4038-8824-d23e1b094958",[])
        old=cur.replace(attention.INTRO,attention.PREVIOUS_INTRO)
        self.assertNotEqual(attention.sha(cur),attention.sha(old))
        self.assertEqual([b for _,b in attention.blocks(old+"\n"+cur)],[old,cur])
        self.assertFalse(list(attention.blocks(cur.replace("candidates","orders",1))))

    def test_T09_T11_T12_ceiling_is_independent_and_never_grants(self):
        chosen=limits.read(b'{"ordinary_effort":"max","autonomous_effort":"high","ordinary_blocks":2,'
                           b'"max_output":1350,"shared_requests":14,"shared_seconds":1440,'
                           b'"shared_rounds":3,"rest_seconds":420}')
        self.assertEqual((chosen.effort(True),chosen.effort(False)),("high","max"))
        self.assertEqual(chosen.narrow(max_output=990).max_output,990)
        for change in [dict(max_output=1500),dict(ordinary_blocks=3),dict(rest_seconds=300),
                       dict(autonomous_effort="max"),dict(shared_requests=15)]:
            with self.assertRaises(Rejected):
                chosen.narrow(**change)
        for change in [dict(max_output=2049),dict(ordinary_blocks=True),dict(shared_requests=181),
                       dict(shared_seconds=10801),dict(shared_rounds=37),dict(rest_seconds=299),
                       dict(external=True),dict(ordinary_effort="low"),dict(autonomous_effort="medium")]:
            with self.assertRaises(Rejected):
                limits.read(canonical(change).encode())
        with tempfile.TemporaryDirectory() as tmp, patch.object(limits,"operator",return_value=chosen):
            base=Path(tmp)/"a"
            (base/"checkpoints/v1").mkdir(parents=True)
            (base.parent/"a.interval").mkdir()
            (base.parent/"a.interval/closed").touch()
            p=focus.Period(str(base),base,{},real=False,clock=lambda:100.,elapsed=lambda:100.)
            self.assertEqual(p.until,1540)
            p.path.mkdir()
            p.active=True
            self.assertEqual(p.begin(1),dict(requests_left=14,limit=3,round=1,
                                              rest_seconds=420,seconds_left=1410))
            for _ in range(14):
                p.reserve()
            with self.assertRaises(Rejected):
                p.reserve()

    def test_T08_T09_T11_real_render_custom_bash_limit_and_effort_to_rpc(self):
        app=runpy.run_path(str(BASE/"deploy/chatgpt-session"))
        probe=runpy.run_path(str(BASE/"deploy/chatgpt-probe"))
        original=app["turn"]
        calls=[]
        def trace(auth,opts,prompt):
            self.assertIsNone(auth)
            self.assertEqual(model.task_hint(prompt),"monolith")
            rest=opts["wake_turns"]
            wire,text=rpc.render(prompt,rpc.wake_instructions(rest))
            rendered=wire+text
            for banned in ("Choose ONE","EXACTLY ONE","Do not do two","then stop","concise finding",
                           "concise conclusion","single thought","one-line","document your reasoning",
                           "must complete","sudo apt","setsid -f","end early","I am concise","GOAL REVIEW","No WORKSPACE.md yet: write one",
                           "fix the address and send again","Send it once, this wake"):
                self.assertNotIn(banned.lower(),rendered.lower())
            for removed in ("autobiographical","counterfactual","A first answer","second voice in the poem",
                            "Follow what holds","a handoff sentence","Browse for pleasure"):
                self.assertNotIn(removed,rendered)
            self.assertIn("private model reasoning",rendered)
            for feature in ("hypothetical","record","Receipts".lower(),"Available Bash turns",
                            "workspace","responder","ACTUAL TITLE", "FINAL","pisces-h01 help",
                            "receiv","untrusted","Each block starts","type=TYPE","thought, action","source=monolith"):
                self.assertIn(feature,rendered)
            self.assertEqual(prompt["max_output"],1200)
            self.assertEqual(opts["requested_effort"],"high")
            calls.append(rest)
            return original(auth,opts,prompt)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(app["launch"].__globals__,turn=trace):
            slot=str(Path(tmp)/"probe")
            with vault.locked(slot,model.SIMULATED,True):
                report={}
                app["launch"](None,probe,report,wake=(slot,1,"ACTUAL TITLE\nA short local text.",[]),
                              controls=limits.Limits(max_output=1200,ordinary_blocks=2,autonomous_effort="high"))
            self.assertEqual(calls,[2,1])
            self.assertEqual([q["effort"] for q in report["requests"]],["high","high"])
            self.assertTrue(report["result"]["complete"] and report["result"]["replay_matches"])
            self.assertEqual(report["ending"],"final_at_limit")
            self.assertEqual(report["calls_limit"],2)

    def test_T09_T11_no_silent_acceptance_above_limit(self):
        common=dict(threadId="a",turnId="t")
        notices=[dict(id=4,result=dict(turn=dict(id="t"))),
                 dict(method="thread/tokenUsage/updated",params=dict(**common,tokenUsage=dict(total=dict(
                      inputTokens=90,outputTokens=2049,reasoningOutputTokens=2001)))),
                 dict(method="item/completed",params=dict(**common,item=dict(type="agentMessage",
                      text=json.dumps({"response":"A small visible output"})))),
                 dict(method="turn/completed",params=dict(**common,turn=dict(id="t",status="completed")))]
        c=client(*notices)
        c.thread="a"
        c.effort="max"
        with self.assertRaisesRegex(rpc.ProtocolError,"output_limit"):
            c.run("sample",maximum=2048)
        self.assertEqual(json.loads(c.p.stdin.getvalue())["params"]["effort"],"max")
        self.assertEqual(c.measured["think_tok"],2001)
        self.assertEqual(focus.failure_receipt(dict(failure="provider_output_limit",
            requests=[dict(measured=c.measured)]))["refused_usage"]["out_tok"],2049)
        refused=dict(failure="provider_output_limit",requests=[])
        self.assertEqual(wake.ending(refused),"provider_output_limit")
        self.assertEqual(focus.failure_receipt(dict(failure="private text"))["category"],"unclassified")

    def test_T08_T11_final_and_forced_stops_are_distinct(self):
        def result(turns, calls, complete, interrupted=False):
            return wake.ending(dict(requests=[dict(wake_turns=turns)],calls_limit=7,result=dict(
                calls=calls,counts=dict(final=int(complete),error=int(not complete)),native_exit=int(not complete),
                complete=complete,interrupted=interrupted)))
        self.assertEqual(result(7,1,True),"voluntary_final")
        self.assertEqual(result(1,7,True),"final_at_limit")
        self.assertEqual(result(1,7,False),"call_limit_without_final")
        self.assertEqual(result(3,5,False),"native_error")
        self.assertEqual(result(1,7,False,True),"provider_network")

    def test_T01_T12_off_is_still_stock(self):
        stock=BASE.parents[1]/"thinkers/monolith/prompt.md"
        self.assertEqual(hashlib.sha256(stock.read_bytes()).hexdigest(),profile.STOCK_PROMPT)
        shellm=BASE.parents[1]/"bin/shellm"
        text=subprocess.check_output([shellm,"--print-system-prompt"],env={
            "PATH":"/usr/bin:/bin","HOME":"/nonexistent"},text=True)
        self.assertIn("solve tasks",text)
        self.assertNotIn("continuing wake",text)
        self.assertNotEqual(model.task_hint(dict(system="untrusted",
                            messages=[dict(content="Choose ONE function for this wakeup")])),"monolith")
