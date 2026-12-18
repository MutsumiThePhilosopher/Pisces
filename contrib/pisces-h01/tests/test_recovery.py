"""Interrupt the real recap path. Replace only model responses and idle waiting time."""
from pathlib import Path
import json
import runpy
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from native import BASE
from long_session import GapClock
from pisces_h01 import native_model
from pisces_h01.codec import Fault, Rejected
from sandbox import interval, night_review, recovery, vault


class Recovery(unittest.TestCase):
    def test_T02_T09_T11_T12_no_reuse_of_failed_window_no_new_identity(self):
        clock=GapClock()
        module=runpy.run_path(str(BASE/"deploy/pisces-wake"))
        wake=module["wake"]
        endpoint=runpy.run_path(str(BASE/"deploy/chatgpt-session"))
        trace=[]
        lost=[]
        def fetch(path):
            if Path(path).name=="chatgpt-session":
                return endpoint
            return runpy.run_path(str(path))
        def model(auth,probe,prompt):
            self.assertIsNone(auth)
            label=native_model.task_hint(prompt)
            trace.append(label)
            if (label=="recap" or lost) and not resumed:
                lost.append(label)
                raise Fault("provider_network")
            return endpoint["turn"](auth,probe,prompt)
        resumed=False
        with tempfile.TemporaryDirectory() as temp, \
                patch.dict(wake.__globals__,runpy=SimpleNamespace(run_path=fetch),
                           time=SimpleNamespace(time=clock.now)), \
                patch.dict(endpoint["launch"].__globals__,turn=model):
            path=Path(temp)/"inspection"
            slot=str(path)
            folder=path.with_suffix(".interval")
            end=clock.base+9*interval.INTERVAL+interval.WINDOW+20
            plan=interval.create(folder,end,False,False,start=clock.base)
            def step(i,g):
                return wake(slot,i==1,False,"Isolated material" if i==1 else None,False,
                            authorize=lambda:g.authorize(285),before_turn=g.reserve)
            def grant():
                return interval.Grant(folder,clock=clock.now,elapsed=clock.elapsed)
            started=grant().run(plan,step,wait=clock.advance)
            i=started["started"]
            self.assertTrue(lost and lost[0]=="recap")
            self.assertGreaterEqual(len(lost),2)
            self.assertEqual(started["last"]["state"],"failed")
            self.assertEqual(started["last"]["controller"]["category"],"ledger")
            self.assertEqual(started["checkpoints"],i-1)
            self.assertTrue((path/"incomplete").is_file())
            control=(path/"incomplete").read_bytes()
            prior={p:p.read_bytes() for p in folder.iterdir()}
            frozen=(path/"guard").read_bytes()
            def prepare(g,failed=i,deadline=end,public=False):
                return recovery.prepare(slot,g,False,failed,deadline,public,False,commit=True)
            with self.assertRaises((Rejected,Fault)):
                night_review.review(slot,True)
            for op in (None,lambda g:prepare(g,i-1),lambda g:prepare(g,deadline=end+1),
                       lambda g:prepare(g,public=True)):
                with self.assertRaises((Rejected,Fault)):
                    grant().run(plan,step,wait=clock.advance,recover=op)
            interval.control(folder,"pause")
            with self.assertRaises((Rejected,Fault)):
                grant().run(plan,step,wait=clock.advance,recover=prepare)
            interval.control(folder,"resume")
            self.assertEqual((path/"incomplete").read_bytes(),control)
            self.assertEqual(len(trace),started["reserved"])
            resumed=True
            after=grant().run(plan,step,wait=clock.advance,recover=prepare)
            self.assertEqual(after["started"],len(plan))
            self.assertEqual(after["reserved"],len(trace))
            self.assertEqual(after["submitted"],0)
            self.assertEqual(after["completed"],len(plan)-1)
            self.assertEqual(after["checkpoints"],len(plan)-1)
            self.assertTrue(all(f.read_bytes()==data for f,data in prior.items()))
            self.assertEqual((path/"guard").read_bytes(),frozen)
            self.assertEqual((path/f"interrupted-{i:02}").read_bytes(),control)
            report=night_review.review(slot,True)
            self.assertTrue(report["closed"] and report["verified"] and not report["running"])
            self.assertEqual(report["reconciled"]["metered"]+len(lost),after["reserved"])
            self.assertEqual(report["unsuccessful"],1)
            brief=runpy.run_path(str(BASE/"deploy/pisces-review"))["report"](report)
            self.assertIn(f'已启动 {len(plan)} 轮，已封存 {len(plan)-1} 轮',brief)
            self.assertIn("未封存的失败 1 轮",brief)
            self.assertIn(f'未确认用量 {report["unmetered"]} 次',brief)
            self.assertEqual([x["utc"] for x in report["history"]],plan)
            self.assertLessEqual(len(trace),3*len(plan))
            self.assertEqual(vault.generation(path/"checkpoints"),len(plan)-1)
            with self.assertRaises((Rejected,Fault)):
                grant().run(plan,step,wait=clock.advance,recover=prepare)
            marker=folder/f"continued-{i:02}.json"
            change=json.loads(marker.read_bytes())
            change["failure_digest"]="0"*64
            marker.write_text(json.dumps(change))
            with self.assertRaises((Rejected,Fault)):
                night_review.review(slot,True)
