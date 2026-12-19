"""Crash a simulated provider after reserving the first private turn. No mock ledger."""
from pathlib import Path
import runpy
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from native import BASE
from sandbox import connected, focus, interval, night_review, vault
from pisces_h01 import native_model
from pisces_h01.codec import Fault, Rejected


class Interruption(unittest.TestCase):
    def test_T02_T11_T12_charge_and_archive_exactly_once_no_dm_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            slot=str(Path(temp)/"research")
            subprocess.run([BASE/"deploy/pisces-night","--offline",slot,"--once"],
                           input=b"An example.",capture_output=True,check=True,timeout=100)
            wake=runpy.run_path(str(BASE/"deploy/pisces-wake"))["wake"]
            trial=runpy.run_path(str(BASE/"deploy/chatgpt-session"))
            stamp=[1764020000.]
            now=lambda:stamp[0]
            def wait(t):
                stamp[0]+=t
            def handover(priority=True,resume=True,recover=False):
                return connected.Connected(slot,base,info,real=False,clock=now,elapsed=now,
                                           priority=priority,resume=resume,recover=recover)
            def run(p,rounds=0):
                return p.run_joined(wake,wait=wait,emit=lambda _:None,offline_rounds=rounds)
            def code(path):
                return trial if Path(path).name=="chatgpt-session" else runpy.run_path(str(path))
            def crash(auth, call, prompt):
                self.assertIsNone(auth)
                self.assertIn("wake_turns",call)
                raise Fault("simulated_provider_loss")
            with vault.locked(slot,native_model.SIMULATED) as (base,info):
                old=focus.Period(slot,base,info,real=False,clock=now,elapsed=now).run(wake,wait=wait)
                run(handover(False,False))
                run(handover(True,False))
                with self.assertRaises(Rejected):
                    handover(recover=True)
                with patch.dict(wake.__globals__,runpy=SimpleNamespace(run_path=code),
                                time=SimpleNamespace(time=now)),patch.dict(trial["launch"].__globals__,turn=crash):
                    lost=run(handover(),1)
                self.assertEqual(lost["closed"]["reason"],"interrupted")
                self.assertEqual(lost["reserved"],lost["totals"]["calls"]+1)
                self.assertTrue(lost["pending"])
                with self.assertRaises(Rejected):
                    handover()
                pending=interval.read(base,"incomplete")
                before=base/"checkpoints"/("v"+str(pending["previous"]))
                files={p:p.read_bytes() for p in before.rglob("*") if p.is_file() and not p.is_symlink()}
                prior=base/"period-01/connected/priority/resume-01"
                with self.assertRaises(Rejected):
                    connected.interrupted_wake(base,focus.status(slot,detailed=True),prior,
                                               dict(pending,previous=pending["previous"]-1))
                current=handover(recover=True)
                self.assertEqual(current.used,lost["reserved"])
                self.assertEqual(current.until,old["until"])
                self.assertTrue((base/"incomplete").exists())
                live=run(current,1)
                self.assertFalse(live["pending"])
                self.assertEqual(interval.read(current.path,"interrupted-guard"),pending)
                self.assertEqual(live["private_dm"]["received"],lost["private_dm"]["received"]+1)
                self.assertEqual(live["attempted"],live["completed"]+1)
                self.assertEqual(live["abandoned"],1)
                self.assertEqual(live["reserved"],live["totals"]["calls"]+1)
                self.assertEqual(live["until"],old["until"])
                self.assertEqual(live["last"]["checkpoint"],pending["previous"]+2)
                self.assertTrue(night_review.review(slot,True)["verified"])
                self.assertTrue(all(p.read_bytes()==content for p,content in files.items()))
                with self.assertRaises(Rejected):
                    handover(recover=True)
