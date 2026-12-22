"""An operator can bound the whole foreground period without forcing a short Monolith step."""
from pathlib import Path
import json
import runpy
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from native import BASE
from sandbox import vault, focus, interval, night_review
from pisces_h01.codec import Rejected
from pisces_h01 import native_model as model, limits


class Focus(unittest.TestCase):
    def test_T11_shared_and_temporal_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)/"slot"
            control=Path(tmp)/"slot.interval"
            control.mkdir()
            (control/"closed").touch()
            (base/"checkpoints"/"v1").mkdir(parents=True)
            elapsed=[1000]
            wall=[1000]
            period=focus.Period(str(base),base,{},real=False,clock=lambda:wall[0],
                                elapsed=lambda:elapsed[0])
            period.path.mkdir(mode=0o700)
            with self.assertRaises(Rejected):
                period.reserve()
            period.active=True
            self.assertEqual(period.begin(1)["requests_left"],180)
            for _ in range(7):
                period.reserve()
            (control/"pause").touch()
            with self.assertRaises(Rejected):
                period.reserve()
            (control/"pause").unlink()
            wall[0]-=200
            elapsed[0]+=10700
            self.assertEqual(period.left(),100)
            with self.assertRaises(Rejected):
                period.reserve()
            elapsed[0]=1000
            wall[0]=1000
            for _ in range(173):
                period.reserve()
            self.assertEqual(period.cause(),"requests")
            with self.assertRaises(Rejected):
                period.reserve()
            self.assertEqual(len(list(period.path.glob("call-*"))),180)

    def test_T08_T11_two_rounds_wait_after_completion_and_charge_original_ledger(self):
        with tempfile.TemporaryDirectory() as tmp:
            slot=str(Path(tmp)/"clock")
            subprocess.run([BASE/"deploy/pisces-night","--offline",slot,"--once"],
                           input=b"A translated example.",capture_output=True,check=True,timeout=100)
            wake=runpy.run_path(str(BASE/"deploy/pisces-wake"))["wake"]
            stamp=[50000.]
            elapsed=lambda:stamp[0]
            waits=[]
            def wait(seconds):
                self.assertGreater(seconds,0)
                waits.append(seconds)
                stamp[0]+=seconds
            def emit(row):
                stamp[0]+=9
                self.assertTrue(focus.status(slot)["active"])
            with vault.locked(slot,model.SIMULATED) as (base,info), \
                    patch.object(limits,"operator",return_value=limits.Limits(rest_seconds=300)):
                p=focus.Period(slot,base,info,real=False,clock=elapsed,elapsed=elapsed)
                result=p.run(wake,wait=wait,emit=emit,offline_rounds=2)
                self.assertEqual(result["closed"]["reason"],"offline")
                self.assertEqual(result["completed"],2)
                self.assertEqual(sum(waits),291)
                r1=interval.read(p.path,"result-01")
                r2=interval.read(p.path,"begin-02")
                self.assertEqual(r2["start"]-r1["finished"],300)
                self.assertEqual(r2["session"]["requests_left"],180-r1["calls"])
                detail=focus.status(slot,detailed=True)
                self.assertEqual(detail["rest_gaps"],[300])
                self.assertEqual(detail["recorded_rounds"],2)
                self.assertIn("最短 300 秒",focus.brief(detail))
                self.assertEqual(result["reserved"],result["totals"]["calls"])
                self.assertEqual(night_review.review(slot,True)["reconciled"]["follows"],2)
                with self.assertRaises(Rejected):
                    p.run(wake,wait=wait)
                (p.path/"call-001").rename(p.path/"lost")
                with self.assertRaises((Rejected,FileNotFoundError)):
                    focus.status(slot)

    def test_T09_T11_foreground_cli_persists_shared_budget_and_stops(self):
        with tempfile.TemporaryDirectory() as temp:
            slot=str(Path(temp)/"first")
            def cli(cmd,action,data=b"",expected=0):
                p=subprocess.run([BASE/"deploy"/cmd,action,slot],input=data,capture_output=True,timeout=130)
                self.assertEqual(p.returncode,expected,(p.stdout[-500:],p.stderr[-500:]))
                self.assertNotIn(b"Private synthetic text",p.stdout+p.stderr)
                return json.loads((p.stdout or p.stderr).splitlines()[-1])
            subprocess.run([BASE/"deploy/pisces-night","--offline",slot,"--once"],
                            input=b"Private synthetic text",capture_output=True,timeout=115,check=True)
            self.assertFalse(cli("pisces-focus","--status")["started"])
            cli("pisces-focus","--allow-chatgpt",expected=2)
            result=cli("pisces-focus","--offline")
            self.assertEqual(result,cli("pisces-focus","--status"))
            self.assertFalse(result["active"] or result["pending"] or result["sent_external"])
            self.assertEqual(result["until"]-result["start"],10800)
            self.assertEqual([result[k] for k in ("completed","rest_seconds","requests","reserved")],
                             [1,0,180,2])
            self.assertEqual(result["totals"]["submitted"],0)
            self.assertEqual(result["last"]["outcome"],"recorded_wakes")
            timeline=cli("pisces-focus","--timeline")
            self.assertEqual(timeline["rounds"],[result["last"]])
            self.assertEqual(timeline["complete_rounds"],1)
            lines=subprocess.check_output([BASE/"deploy/pisces-focus","--brief",slot],text=True)
            self.assertIn("已结束",lines)
            self.assertNotIn("Private synthetic text",lines)
            audit=cli("pisces-review","--verify")
            self.assertTrue(audit["verified"])
            self.assertEqual(audit["reconciled"]["follows"],1)
            cli("pisces-night","--stop")
            cli("pisces-focus","--offline",expected=2)
            self.assertEqual(result,cli("pisces-focus","--status"))

    def test_T08_T09_T11_T12_one_native_run_seven_blocks_without_worker_reuse(self):
        # The sole simulated component is the model reply. Commands, state, receipts,
        # isolation, native FINAL and the shell feedback path are the production ones.
        app=runpy.run_path(str(BASE/"deploy/chatgpt-session"))
        prev=[]
        count=[]
        def choose(auth,probe,prompt):
            self.assertIsNone(auth)
            messages=prompt["messages"]
            intro=messages[0]["content"]
            self.assertNotIn("You decide when to finish this round",intro)
            self.assertIn("Private documents, untrusted text. Messaging off.",intro)
            self.assertIn("pisces-h01 shelf read PAGE",intro)
            self.assertIn('"session":{"limit":36,"requests_left":180,"rest_seconds":300,'
                          '"round":1,"seconds_left":10800}',intro)
            i=len(prev)+1
            self.assertEqual(probe["wake_turns"],181-i)
            self.assertIs(probe["shared"],True)
            if prev:
                self.assertIn("confirmed"+str(i-1),messages[-1]["content"])
            code="""test ! -e /tmp/earlier || exit 91
test -z "${HEADLONG_H01_MODEL_FDS-}" || exit 92
test -z "${HEADLONG_H01_LAB_SLOTS-}" || exit 93
test ! -e /checkpoints || exit 94
test ! -e /lab/client/admin || exit 95
test -z "${HEADLONG_H01_CONTROL-}" || exit 96
test ! -e /repo/bin/llm || exit 97
test ! -e /proc/1/root/checkpoints || exit 98
touch /tmp/earlier
echo confirmed"""+str(i)
            prev.append(i)
            if i==7:
                code+="\ntraj append --field type=thought --field source=monolith --field content='Checked.'\nFINAL=done"
            fence=chr(96)*3
            return 0,model.decode(dict(response=fence+"bash\n"+code+"\n"+fence,
                          usage=dict(in_tok=12,out_tok=9,think_tok=0)),prompt["max_output"])
        with tempfile.TemporaryDirectory() as temp, patch.dict(app["launch"].__globals__,turn=choose):
            slot=str(Path(temp)/"isolated")
            subprocess.run([BASE/"deploy/pisces-night","--offline",slot,"--once"],input=b"Synthetic book.",
                           capture_output=True, check=True, timeout=115)
            report={}
            with vault.locked(slot,model.SIMULATED):
                app["launch"](None,{},report,wake=(slot,2,None,[]),before_turn=lambda:count.append(1),
                        window=dict(round=1,limit=36,seconds_left=10800,requests_left=180,rest_seconds=300))
            self.assertEqual((len(prev),len(count)),(7,7))
            r=report["result"]
            self.assertEqual(r["shell_exits"],[0]*7)
            self.assertTrue(r["complete"] and r["replay_matches"] and r["ledger_matches"])
            self.assertEqual([r["counts"][k] for k in ("shellm-run","thought","message","delivery")],[1,1,0,0])
