from collections import Counter
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest

from native import BASE
from sandbox import interval, night_review
from pisces_h01.codec import Rejected


def summary(slot, mode):
    return subprocess.run([BASE/"deploy/pisces-review",mode,slot],capture_output=True,timeout=90)


class Review(unittest.TestCase):
    def test_observation_is_visible_even_with_zero_thought_and_action(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/"grant"
            plan=interval.create(folder,500,False,False,start=0,once=True)
            self.assertEqual(plan,[0])
            event=dict(index=1,state="completed",started=0,ended=25,checkpoint=1,
                       counts=dict(observation=1,final=1))
            interval.write_private(folder/"pulse-01.json",json.dumps(event).encode())
            s=interval.state(folder)
            self.assertEqual([s["native_totals"][k] for k in ("thought","action","observation")],[0,0,1])
            view=runpy.run_path(str(BASE/"deploy/pisces-review"))["report"]
            metrics=dict.fromkeys(night_review.METRICS,0)
            metrics.update(recorded_wakes=1,report_mean_brier_micro=None)
            s.update(verified=True,closed=True,history=[dict(utc=0,elapsed=25)],
                     reconciled=metrics,unsuccessful=0)
            self.assertIn("原生思考记录 0 条，行动记录 0 条，观察记录 1 条",view(s))

    def test_single_foreground_wake_uses_fresh_slot_and_only_one_grant(self):
        with tempfile.TemporaryDirectory() as tmp:
            slot=Path(tmp)/"new"
            with self.assertRaisesRegex(Rejected, "single_wake"):
                interval.create(slot,1500,False,False,start=0,once=True)
            self.assertFalse(slot.exists())
            cmd=[BASE/"deploy/pisces-night","--offline",slot,"--once"]
            p=subprocess.run(cmd,input=b"Synthetic page only.",capture_output=True,timeout=110)
            self.assertEqual(p.returncode,0,p.stdout[:240])
            self.assertNotIn(b"Synthetic page only",p.stdout)
            out=json.loads(p.stdout)
            self.assertTrue(out["verified"] and out["closed"] and not out["running"])
            self.assertEqual([out[k] for k in ("started","planned","completed","model_calls")],[1,1,1,3])
            self.assertEqual(out["outcome"],"recorded_wakes")
            self.assertEqual(out["last"]["efforts"],["medium","medium"])
            self.assertEqual(out["last"]["think_tok"],0)
            self.assertEqual(out["last"]["shell_exits"],[0,0])
            self.assertFalse(out["external_messaging"])
            self.assertEqual(out["reconciled"]["stdout_wakes"],1)
            self.assertEqual(out["reconciled"]["note_files"],1)
            check=summary(slot,"--verify")
            self.assertEqual(check.returncode,0)
            self.assertEqual(json.loads(check.stdout)["reconciled"],out["reconciled"])
            self.assertEqual(subprocess.run(cmd,input=b"Do not replace",capture_output=True).returncode,2)
            receipt=slot.with_suffix(".interval")/"pulse-01.json"
            data=json.loads(receipt.read_bytes())
            receipt.write_text(json.dumps(dict(data,think_tok=7)))
            self.assertEqual(summary(slot,"--verify").returncode,4)

    def test_T10_T11_activity_counts_only_regular_notes_and_distinguishes_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            place=Path(tmp)/"workdir"
            place.mkdir()
            (place/"title.md").write_bytes(b"Example")
            (place/"outside.md").symlink_to("/nonexistent")
            (place/"folder.md").mkdir()
            (place/"page.log").write_bytes(b"Ignore")
            counts=Counter()
            night_review.activity([
                {"type":"idle","run_id":"a"}, {"type":"shell-output","run_id":"a"},
                {"type":"final","run_id":"a"}, {"type":"idle","run_id":"a"},
                {"type":"shell-output","run_id":"b"}], Path(tmp), counts)
            self.assertEqual(dict(counts), dict(idle_within_run=1,idle_other=1,note_files=1,note_bytes=7))

    def test_T02_T09_T11_interval_command_and_read_only_history_reconciliation(self):
        with tempfile.TemporaryDirectory() as tmp:
            slot=Path(tmp)/"fresh"
            end=(datetime.now(timezone.utc)+timedelta(seconds=590)).strftime("%Y-%m-%dT%H:%M:%SZ")
            p=subprocess.run([BASE/"deploy/pisces-night","--offline",slot,end],input=b"Local synthetic book.",
                             capture_output=True,timeout=100)
            self.assertEqual(p.returncode,0,p.stdout[:240])
            self.assertEqual(json.loads(p.stdout)["completed"],1)
            versions=slot/"checkpoints"
            save=next(versions.glob("v1/ids/pisces/trajectories/*/trajectory.jsonl"))
            initial=save.read_bytes()
            p=summary(slot,"--timeline")
            self.assertEqual(p.returncode,0)
            s=json.loads(p.stdout)
            self.assertTrue(s["closed"] and not s["real"] and not s["verified"])
            self.assertEqual(s["submitted"],0)
            self.assertEqual(s["reserved"],2)
            self.assertNotIn(b"Local synthetic",p.stdout)
            p=summary(slot,"--verify")
            self.assertEqual(p.returncode,0,p.stderr[:120])
            self.assertTrue(json.loads(p.stdout)["verified"])
            self.assertEqual(json.loads(p.stdout)["reconciled"]["metered"],2)
            self.assertEqual(json.loads(p.stdout)["reconciled"]["report_registered"],0)
            self.assertIsNone(json.loads(p.stdout)["reconciled"]["report_mean_brier_micro"])
            self.assertEqual(json.loads(p.stdout)["reconciled"]["note_files"],1)
            self.assertNotIn(b"MyNotes",p.stdout+p.stderr)
            self.assertEqual(save.read_bytes(),initial)
            self.assertNotIn(b"Local synthetic",p.stdout+p.stderr)
            short=summary(slot,"--brief")
            self.assertEqual(short.returncode,0)
            self.assertNotIn(b"Local synthetic",short.stdout+short.stderr)
            self.assertIn("离线模型，已结束".encode(),short.stdout)
            self.assertIn("无可评分样本".encode(),short.stdout)
            self.assertIn("实际提交 0 次".encode(),short.stdout)
            self.assertIn("原生运行内计量 2 次".encode(),short.stdout)
            # Keep the number of files constant but attribute one reservation
            # to the wrong generation. Totals alone cannot detect this.
            folder=slot.with_suffix(".interval")
            original=folder/"turn-01-1"
            stray=folder/"turn-02-1"
            original.rename(stray)
            self.assertEqual(summary(slot,"--verify").returncode,4)
            self.assertEqual(summary(slot,"--brief").returncode,4)
            stray.rename(original)
            self.assertEqual(summary(slot,"--verify").returncode,0)
            # Corrupt only this throwaway synthetic record. Do not repair or regenerate it.
            broken=initial.replace(b"Local synthetic book.",b"Wrong synthetic book.")
            self.assertNotEqual(broken,initial)
            save.write_bytes(broken)
            p=summary(slot,"--verify")
            self.assertEqual(p.returncode,4)
            self.assertFalse(json.loads(p.stderr)["verified"])
            self.assertEqual(save.read_bytes(),broken)
            self.assertNotIn(b"synthetic",p.stdout+p.stderr)

    def test_T02_T11_prefix_and_ledger_integrity_over_two_real_steps(self):
        wake=runpy.run_path(str(BASE/"deploy/pisces-wake"))["wake"]
        with tempfile.TemporaryDirectory() as tmp:
            slot=Path(tmp)/"slots"
            records=[]
            for n in (1,2):
                out=wake(str(slot),n==1,False,"Example" if n==1 else None,False)
                self.assertTrue(out["ok"])
                d=out["result"]
                records.append(dict(checkpoint=n,state="completed",counts=d["counts"],shell_exits=d["shell_exits"],
                                    reserved=d["calls"],unmetered=0,web_reads=0,**d["usage"]))
            details=night_review.inspect(str(slot),records)
            self.assertEqual(details["metered"],4)
            self.assertEqual(details["run_metered"],4)
            self.assertEqual(details["other_metered"],0)
            log=next((slot/"checkpoints/v2/ids/pisces").glob("trajectories/*/trajectory.jsonl"))
            original=log.read_bytes()
            log.write_bytes(original.replace(b"Example",b"EXAMPLE",1))
            self.assertNotEqual(log.read_bytes(),original)
            with self.assertRaises(Rejected):
                night_review.inspect(str(slot),records)
            log.write_bytes(original)
            ledger=slot/"checkpoints/v2/ids/pisces/usage/llm.jsonl"
            lines=ledger.read_bytes().splitlines(keepends=True)
            ledger.write_bytes(b"".join(lines[1:]))
            with self.assertRaises(Rejected):
                night_review.inspect(str(slot),records)
