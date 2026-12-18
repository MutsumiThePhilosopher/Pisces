"""Interrupt the simulated provider only. Keep the actual adapter, sandbox and checkpoint path."""
from pathlib import Path
import runpy
import tempfile
import unittest
from unittest.mock import patch

from native import BASE
from pisces_h01.codec import Fault
from sandbox import vault


class NetworkLoss(unittest.TestCase):
    def test_T02_T09_T11_failed_model_call_is_not_an_answer_or_a_retry(self):
        session = runpy.run_path(str(BASE/"deploy/chatgpt-session"))
        launch = session["launch"]
        probe = runpy.run_path(str(BASE/"deploy/chatgpt-probe"))
        turn = session["turn"]
        calls = []
        interrupt = [1, 3]

        def offline(*args):
            calls.append(1)
            if len(calls) in interrupt:
                raise Fault("provider_network")
            return turn(*args)

        with tempfile.TemporaryDirectory() as tmp, patch.dict(launch.__globals__, turn=offline):
            slot = Path(tmp)/"trial"
            for index in range(1,4):
                report = {}
                with vault.locked(str(slot),session["model"].SIMULATED,index==1):
                    launch(None,probe,report,wake=(str(slot),index,"Isolated material" if index==1 else None,[]))
                result = report["result"]
                self.assertEqual(len(result["interrupted"]), int(index!=3))
                self.assertEqual(result["complete"],index==3)
                self.assertEqual(result["calls"],1 if index==1 else 2)
                self.assertTrue(result["ledger_matches"] and result["replay_matches"] and result["paused"])
                self.assertEqual(result["usage"],dict(in_tok=13*(index-1),out_tok=7*(index-1)))
                self.assertEqual(vault.generation(slot/"checkpoints"),index)
                self.assertEqual(result["counts"]["delivery"],0)
                if index==1:
                    self.assertEqual(result["counts"]["shell-output"],0)
                    self.assertEqual(result["counts"]["final"],0)
                if index==2:
                    self.assertEqual(result["shell_exits"],[0])
            self.assertEqual(len(calls),5)
            self.assertEqual((slot/"checkpoints/v3/ids/pisces/workdir/MyNotes.md").read_text(),
                             "first\nresumed\n")
