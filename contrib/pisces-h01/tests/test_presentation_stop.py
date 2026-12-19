"""An unsubmitted boundary fault between two real isolated checkpoints."""
from pathlib import Path
import os
import runpy
import tempfile
import time
import unittest
from unittest.mock import patch

from native import BASE
from test_low_context import seed
from pisces_h01 import native_model
from pisces_h01.codec import Rejected, canonical, parse
from pisces_h01.config import write_private
from sandbox import connected, focus, interval, night_review, slack_operator, vault


class Presend(unittest.TestCase):
    def test_T02_T08_T10_T12_rejected_input_retains_lease_and_prioritizes_dm(self):
        with tempfile.TemporaryDirectory() as td:
            slot=str(Path(td)/"demo")
            seed(slot)
            wake=runpy.run_path(str(BASE/"deploy/pisces-wake"))["wake"]
            t=[int(time.time())-900]
            def clock():
                return t[0]
            def wait(s):
                t[0]+=s
            def interrupt(*args,**kwargs):
                p=kwargs["period"]
                if p.completed==0:
                    return wake(*args,**kwargs)
                # Fault injection only at the presend boundary. No request,
                # reply, usage or successful checkpoint is manufactured.
                seq=vault.generation(p.base/"checkpoints",48)
                view=night_review.review(slot,True,measured=True)
                count=sum(r[k]["calls"] for r in view["reconciled"]["measurements"]
                          for k in ("native","auxiliary"))
                p.begin(seq)
                write_private(p.base/"incomplete",canonical(dict(
                    previous=seq,attempted=int(t[0]))).encode())
                report=dict.fromkeys(native_model.COUNTS,-1)
                report.update(reserved=1,ledger=count,paused=1,presentations=seq+1,
                              phase="dispatch",category="missing_receipt")
                return dict(ok=False,failure="trial_failed",controller=report)
            with vault.locked(slot,native_model.SIMULATED) as (base,info):
                p=connected.Connected(slot,base,info,priority=True,real=False,
                                      fresh=True,clock=clock,elapsed=clock)
                with patch.object(slack_operator.Rehearsal, "begin", return_value=None):
                    bad=p.run_joined(interrupt,emit=lambda _:None,wait=wait)
            self.assertEqual(bad["completed"],1)
            self.assertTrue(bad["pending"])
            self.assertEqual(bad["issue"]["submitted"],0)
            self.assertEqual(bad["reserved"],bad["totals"]["calls"])
            old=base/"incomplete"
            prior=old.read_bytes()
            receipts={q:q.read_bytes() for q in p.path.iterdir() if q.is_file()}
            last=bad["last"]["boundary"]
            policy=dict(previous=2,until=bad["until"],reserved=bad["reserved"],
                        shared_max_output=last["max_output"],shared_timeout=last["worker_seconds"])
            def check(**changes):
                return connected.continue_presentation(slot,False,None,None,
                        canonical(dict(policy,**changes)).encode(),check=True)
            self.assertFalse(check()["started"])
            for name in policy:
                with self.subTest(field=name),self.assertRaises(Rejected):
                    check(**{name:policy[name]+1})
            issue=p.path/"interruption"
            for delta in (dict(submitted=1),dict(controller=dict(bad["issue"]["controller"],ledger=0)),
                          dict(controller=dict(bad["issue"]["controller"],phase="projection")),
                          dict(controller=dict(bad["issue"]["controller"],reserved=2))):
                issue.write_text(canonical(dict(bad["issue"],**delta)))
                with self.assertRaises(Rejected):
                    check()
                issue.write_bytes(receipts[issue])
            for location in (p.path/"input-03",base/"dialog-03.json",p.control/"pause",p.control/"stop"):
                write_private(location,b"{}")
                with self.assertRaises(Rejected):
                    check()
                location.unlink()
            self.assertEqual(old.read_bytes(),prior)
            events=[]
            state=connected.continue_presentation(slot,False,wake,events.append,canonical(policy).encode())
            self.assertFalse(state["pending"] or state["issue"], state["issue"])
            self.assertEqual(state["until"],bad["until"])
            self.assertEqual(state["start"],bad["start"])
            self.assertEqual(state["reserved"],state["totals"]["calls"])
            self.assertEqual(state["attempted"],3)
            self.assertEqual(state["completed"],2)
            self.assertEqual(state["private_dm"]["simulated"],1)
            self.assertEqual(events[0]["decision"],"simulated")
            self.assertEqual(state["rejected_prompts"],1)
            self.assertEqual(state["last"]["checkpoint"],4)
            self.assertEqual(focus.status(slot, detailed=True)["dialogs"][0]["checkpoint"],3)
            self.assertTrue(night_review.review(slot,True,measured=True)["verified"])
            self.assertFalse(old.exists())
            saved=p.path/"resume-01/presentation-guard"
            self.assertEqual(saved.read_bytes(),prior)
            self.assertTrue(all(q.read_bytes()==v for q,v in receipts.items()))
            with self.assertRaises(Rejected):
                check()
            if os.getenv("H01_EVIDENCE"):
                (Path(os.environ["H01_EVIDENCE"])/"preflight.json").write_text(canonical(dict(
                    fault_injected=True, submitted=0, charged_before=bad["reserved"],
                    charged_after=state["reserved"],attempted=state["attempted"],
                    completed=state["completed"],prior_unchanged=True,first=events[0]["decision"],
                    unchanged_deadline=True,checkpoint=state["last"]["checkpoint"],
                    original_guard_retained=True))+"\n")
            saved.write_text(canonical(dict(parse(prior),previous=1)))
            with self.assertRaises(Rejected):
                focus.status(slot)
