"""Interleave a verified Slack envelope and ordinary native work without a new grant."""
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest

from native import BASE
from sandbox import connected, focus, interval, night_review, slack_api, vault
from pisces_h01 import native_model, limits
from unittest.mock import patch
from pisces_h01.codec import Rejected
from test_slack_pair import BINDING, FakeWeb, synthetic


class Joined(unittest.TestCase):
    def test_T10_T12_only_this_period_since_binding(self):
        web=FakeWeb()
        web.items=[dict(user=BINDING["peer"],ts="1764020000.000001",type="message",text="hi")]
        def get(start=None,after="1764019999.000000"):
            return slack_api.next_message(synthetic(),BINDING,after,1764026000.,rpc=web,period_start=start)
        self.assertIsNone(get())
        self.assertEqual(get(1764019800)[1],"hi")
        self.assertIsNone(get(1764020001))
        self.assertIsNone(get(1764019800,web.items[0]["ts"]))
        with self.assertRaises(Rejected):
            get(1764000000)
        with self.assertRaises(Rejected):
            get(1764026001)

    @patch.object(limits,"operator",return_value=limits.Limits(rest_seconds=300))
    def test_T02_T08_T09_T11_T12_same_native_root_no_new_budget(self,_):
        with tempfile.TemporaryDirectory() as temp:
            slot=str(Path(temp)/"fish")
            subprocess.run([BASE/"deploy/pisces-night","--offline",slot,"--once"],
                           input=b"Public domain example.",capture_output=True,check=True,timeout=120)
            wake=runpy.run_path(str(BASE/"deploy/pisces-wake"))["wake"]
            stamp=[1764020000.]
            get=lambda:stamp[0]
            def wait(t):
                stamp[0]+=t
            events=[]
            with vault.locked(slot,native_model.SIMULATED) as (base,info):
                original=focus.Period(slot,base,info,real=False,clock=get,elapsed=get)
                old=original.run(wake,wait=wait)
                session=connected.Connected(slot,base,info,real=False,clock=get,elapsed=get)
                with self.assertRaises(Rejected):
                    session.reserve_dialog(2)
                with self.assertRaises(Rejected):
                    session.reserve()
                result=session.run_joined(wake,wait=wait,emit=events.append,offline_rounds=1)
                self.assertEqual(result["start"],old["start"])
                self.assertEqual(result["until"],old["until"])
                self.assertEqual(result["private_dm"]["simulated"],1)
                self.assertEqual(result["private_dm"]["received"],1)
                self.assertEqual(result["private_dm"]["polls"],1)
                self.assertFalse(result["sent_external"])
                self.assertEqual(result["completed"],2)
                self.assertEqual(result["reserved"],result["totals"]["calls"])
                self.assertEqual(result["closed"]["reason"],"offline")
                self.assertEqual(result["last"]["checkpoint"],4)
                status=focus.status(slot,detailed=True)
                self.assertGreaterEqual(min(status["rest_gaps"]),300)
                self.assertEqual(status["dialogs"][0]["checkpoint"],3)
                self.assertEqual(len(events),2)
                self.assertEqual(status["totals"]["submitted"],0)
                self.assertEqual(interval.read(session.path,"begin-02")["session"]["requests_left"],
                                 180-old["reserved"]-status["private_dm"]["calls"])
                self.assertIn("已核对 1 条",focus.brief(status))
                self.assertEqual(night_review.review(slot,True)["reconciled"]["slack_simulated"],1)
                with self.assertRaises(Rejected):
                    session.run_joined(wake,wait=wait,emit=events.append)
                (session.path/"call-003").rename(session.path/"hidden")
                with self.assertRaises((OSError,Rejected)):
                    focus.status(slot)

    @patch.object(limits,"operator",return_value=limits.Limits(rest_seconds=300))
    def test_T02_T11_grant_reconciles_the_first_reply_before_join(self,_):
        import time
        from pisces_h01.codec import canonical
        from pisces_h01.config import write_private
        from sandbox import slack_operator
        with tempfile.TemporaryDirectory() as temp:
            slot=str(Path(temp)/"first")
            subprocess.run([BASE/"deploy/pisces-night","--offline",slot,"--once"],
                           input=b"Independent example.",capture_output=True,check=True,timeout=120)
            wake=runpy.run_path(str(BASE/"deploy/pisces-wake"))["wake"]
            old=focus.launch(slot,False,wake,lambda _:None)
            base,info=vault.layout(slot)
            pre=dict(start=int(time.time()),prior=old["reserved"],reserved=6,checkpoint=3)
            write_private(base/"period-01"/"first-private",canonical(pre).encode())
            result=slack_operator.operate(slot,"reply",live=False)
            self.assertTrue(result["verified"] and result["simulated"])
            stamp=[time.time()]
            def wait(t):
                stamp[0]+=t
            get=lambda:stamp[0]
            with vault.locked(slot,native_model.SIMULATED) as (base,info):
                session=connected.Connected(slot,base,info,real=False,clock=get,elapsed=get)
                self.assertEqual(session.used,old["reserved"]+result["calls"])
                current=session.run_joined(wake,wait=wait,emit=lambda _:None,offline_rounds=1)
                self.assertEqual(current["private_dm"]["received"],1)
                self.assertEqual(current["completed"],2)
                self.assertEqual(current["last"]["checkpoint"],4)
                self.assertEqual(current["totals"]["calls"],current["reserved"])
                self.assertEqual(current["totals"]["submitted"],0)
                self.assertEqual(current["until"],old["until"])
                self.assertEqual(current["until"]-current["start"],10800)
                self.assertEqual(night_review.review(slot,True)["reconciled"]["slack_exchanges"],1)
                rapid=connected.Connected(slot,base,info,real=False,clock=get,elapsed=get,priority=True)
                updated=rapid.run_joined(wake,wait=wait,emit=lambda _:None,offline_rounds=1)
                self.assertTrue(updated["priority"])
                self.assertEqual(updated["private_dm"]["interval_s"],2)
                self.assertEqual(updated["private_dm"]["received"],2)
                self.assertEqual(updated["private_dm"]["polls"],2)
                self.assertEqual(updated["completed"],3)
                self.assertEqual(updated["last"]["checkpoint"],6)
                self.assertEqual(updated["until"],old["until"])
                self.assertEqual(updated["totals"]["calls"],updated["reserved"])
                self.assertEqual(updated["totals"]["submitted"],0)
                self.assertEqual(night_review.review(slot,True)["reconciled"]["slack_exchanges"],2)
                detail=focus.status(slot,detailed=True)
                self.assertGreaterEqual(min(detail["rest_gaps"]),300)
                self.assertEqual([x["checkpoint"] for x in detail["dialogs"]],[3,5])
                with self.assertRaises(Rejected):
                    connected.Connected(slot,base,info,real=False,clock=get,elapsed=get,priority=True)
                resume=connected.Connected(slot,base,info,real=False,clock=get,elapsed=get,
                                           priority=True,resume=True)
                self.assertEqual(resume.used,updated["reserved"])
                self.assertEqual(resume.until,updated["until"])
                final=resume.run_joined(wake,wait=wait,emit=lambda _:None,offline_rounds=1)
                self.assertEqual(final["resumptions"],1)
                self.assertEqual(final["completed"],4)
                self.assertEqual(final["reserved"],final["totals"]["calls"])
                self.assertEqual(final["until"],old["until"])
                self.assertEqual(final["private_dm"]["received"],3)
                final=focus.status(slot,detailed=True)
                self.assertEqual([x["checkpoint"] for x in final["dialogs"]],[3,5,7])
                self.assertEqual([x["checkpoint"] for x in final["rounds"]],[2,4,6,8])
                self.assertGreaterEqual(min(final["rest_gaps"]),300)
                (resume.path/"call-{:03}".format(final["reserved"])).rename(resume.path/"missing")
                with self.assertRaises((Rejected,OSError)):
                    focus.status(slot)
