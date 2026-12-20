"""Vary only the simulated model's answers. Let the original Monolith add any fallback."""
from pathlib import Path
import contextlib
import io
import json
import os
import runpy
import signal
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from native import BASE
from sandbox import night_review, vault
from pisces_h01.codec import Fault


class WakeChoice(unittest.TestCase):
    def test_single_wake_reports_fallback_instead_of_claiming_an_activity(self):
        # Replace only the model. Keep the real CLI, native append, reader,
        # immutable slot, provider accounting and exit code paths.
        main=runpy.run_path(str(BASE/"deploy/pisces-night"))["main"]
        command=runpy.run_path(str(BASE/"deploy/pisces-wake"))
        start=command["wake"]
        session=runpy.run_path(str(BASE/"deploy/chatgpt-session"))
        original={s:signal.getsignal(s) for s in (signal.SIGTERM,signal.SIGHUP)}
        mask=os.umask(0o077)
        self.addCleanup(os.umask,mask)
        for s,handler in original.items():
            self.addCleanup(signal.signal,s,handler)
        def launch(path):
            return {"wake":start} if Path(path).name=="pisces-wake" else runpy.run_path(str(path))
        def provide(path):
            return session if Path(path).name=="chatgpt-session" else runpy.run_path(str(path))
        def answer(auth,opts,prompt):
            self.assertIsNone(auth)
            self.assertEqual(opts["wake_turns"],3)
            fence=chr(96)*3
            obj=dict(response=fence+"bash\nFINAL='No appended step.'\n"+fence,
                     usage=dict(in_tok=9,out_tok=11,think_tok=0))
            return 0,session["model"].decode(obj,prompt["max_output"])
        out=io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(out), \
                patch.dict(main.__globals__,runpy=SimpleNamespace(run_path=launch)), \
                patch.dict(start.__globals__,runpy=SimpleNamespace(run_path=provide)), \
                patch.dict(session["launch"].__globals__,turn=answer), \
                patch.object(sys,"stdin",SimpleNamespace(buffer=io.BytesIO(b"Synthetic only"))):
            rc=main(["--offline",str(Path(tmp)/"isolated"),"--once"])
            data=json.loads(out.getvalue())
            self.assertEqual(rc,5)
            self.assertTrue(data["verified"] and data["closed"] and not data["running"])
            self.assertEqual(data["reserved"],1)
            self.assertEqual(data["outcome"],"post_final_idle_wakes")
            self.assertEqual(data["reconciled"]["recorded_wakes"],0)
            self.assertEqual(data["reconciled"]["explicit_idle_wakes"],0)
            out.seek(0)
            out.truncate()
            rc=command["main"](["--offline-follow",str(Path(tmp)/"isolated")])
            later=json.loads(out.getvalue())
            self.assertEqual(rc,5)
            self.assertTrue(later["verified"])
            self.assertEqual(later["outcome"],"post_final_idle_wakes")
            self.assertEqual(later["reconciled"]["follow_recorded"],0)
            self.assertEqual(later["reconciled"]["follow_post_final_idle"],1)
            self.assertEqual(later["reconciled"]["post_final_idle_wakes"],1)

    def test_T02_T09_T11_actual_work_idle_and_stock_fallback_are_not_interchangeable(self):
        session=runpy.run_path(str(BASE/"deploy/chatgpt-session"))
        probe=runpy.run_path(str(BASE/"deploy/chatgpt-probe"))
        launch,model=session["launch"],session["model"]
        answers=[
            ("FINAL='Ended without an append.'", "post_final_idle_wakes"),
            ("traj append --field type=idle --field source=monolith --field content=idle\n"
             "FINAL='No task.'", "explicit_idle_wakes"),
            ("traj append --field type=observation --field source=monolith --field content=idle\n"
             "FINAL='A local observation.'", "recorded_wakes"),
            ("printf '%s' '{\"hypothesis\":\"An alternative explanation\"}' | pisces-h01 imagine\n"
             "FINAL='Hypothesis only.'", "recorded_wakes"),
            (None, "unclassified_wakes"),
        ]
        issued=[]
        def controlled(auth, _, prompt):
            self.assertIsNone(auth)
            stream=prompt["messages"]
            self.assertEqual(model.task_hint(prompt), "monolith")
            self.assertFalse(any("Follow what holds your interest" in x["content"] for x in stream))
            self.assertTrue(any("H01 queries and proposals:" in x["content"] for x in stream))
            self.assertIn("Headlong Monolith Bash protocol",prompt["system"])
            self.assertFalse(any("Choose ONE function for this wakeup" in x["content"] for x in stream))
            self.assertTrue(any("pisces-h01 shelf read PAGE" in x["content"] for x in stream))
            issued.append(1)
            if code is None:
                raise Fault("provider_network")
            fence=chr(96)*3
            reply=dict(response=fence+"bash\n"+code+"\n"+fence,
                       usage=dict(in_tok=16,out_tok=14,think_tok=0))
            return 0,model.decode(reply,prompt["max_output"])

        records=[]
        series=[]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(launch.__globals__,turn=controlled):
            slot=Path(tmp)/"activity"
            for index,(code,choice) in enumerate(answers,1):
                report={}
                with vault.locked(str(slot),model.SIMULATED,index==1):
                    launch(None,probe,report,wake=(str(slot),index,"Isolated example." if index==1 else None,[]))
                result=report["result"]
                self.assertEqual(len(issued),index)
                self.assertEqual(result["complete"],code is not None)
                self.assertTrue(result["ledger_matches"] and result["replay_matches"] and result["paused"])
                self.assertEqual(result["counts"]["delivery"],0)
                self.assertEqual(result["shell_exits"],[0] if code else [])
                state="completed" if result["complete"] else "partial"
                records.append(dict(state=state,checkpoint=index,counts=result["counts"],
                                    shell_exits=result["shell_exits"],reserved=result["calls"],
                                    unmetered=len(result["interrupted"]),web_reads=0,**result["usage"]))
                checked=night_review.inspect(str(slot),records)
                labels={k:checked[k] for k in night_review.WAKE_CHOICES}
                series.append(dict(index=index,state=state,counts=result["counts"],shell=result["shell_exits"],
                                   cumulative=labels))
                self.assertEqual(sum(labels.values()),index)
                self.assertEqual(labels[choice],sum(row[1]==choice for row in answers[:index]))
                if index==1:
                    self.assertEqual((checked["idle_within_run"],checked["idle_other"]),(0,1))
                if index==2:
                    self.assertEqual((checked["idle_within_run"],checked["idle_other"]),(1,1))
                if index==4:
                    self.assertEqual(result["counts"]["h01.request"],1)
                before=records.copy()
                self.assertEqual(checked,night_review.inspect(str(slot),before))
            self.assertEqual(checked["metered"],4)
            self.assertEqual(len(issued),5)
        if os.environ.get("H01_EVIDENCE"):
            (Path(os.environ["H01_EVIDENCE"])/"wake-outcomes.json").write_text(
                json.dumps(dict(real_model=False,history=series,verified=checked),indent=2)+"\n")

    def test_T12_disallow_misattributing_other_runs_and_metadata_as_actions(self):
        choice=night_review.wake_choice
        ok="completed"
        seq=[dict(type="shellm-run",step_id="x"),dict(type="shell-output",run_id="x"),
             dict(type="final",run_id="x"),dict(type="idle",source="monolith",run_id="x")]
        self.assertEqual(choice(seq,ok),"post_final_idle_wakes")
        for data in (seq[1:],seq[:-1],seq+[seq[-1]],seq+[dict(type="thought",run_id="another")],
                     seq[:2]+[dict(type="final",run_id="other"),seq[-1]],
                     seq[:-1]+[dict(seq[-1],source="not-monolith")],seq[:1]+seq):
            self.assertEqual(choice(data,ok),"unclassified_wakes")
        self.assertEqual(choice(seq,"partial"),"unclassified_wakes")
        seq.insert(1,dict(type="reasoning",run_id="x",cmd="traj append --field type=thought"))
        self.assertEqual(choice(seq,ok),"post_final_idle_wakes")
