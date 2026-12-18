"""Identical call caps and input. Only the warning or background selection differs."""
import json
import random
import tempfile
import unittest

from native import Native
from choices import data as delivered
from test_dispatch import prepare, save
from test_prediction import forecast, item, result
from pisces_h01 import attention, budget
from pisces_h01.cli import expand
from pisces_h01.runtime import describe, replay, session
from pisces_h01.store import rows, state_digest


class NativeResource(unittest.TestCase):
    def test_T05_T08_T09_T10_metered_call_error_and_episode_then_real_second_reading(self):
        reports=[]
        topic="reading-"+format(random.Random(15007).getrandbits(30),"x")
        for arm in ("low","normal","no_background","disabled"):
            with tempfile.TemporaryDirectory() as loc, Native(loc) as n:
                c=prepare(n,"resource-step",calls=3,low_calls=2 if arm=="low" else 1,
                          background=arm!="no_background",attention=arm!="disabled")
                history=n.append("thought", source="monolith",content="Possible cost of "+topic)
                with session(c) as r:
                    episode=r.propose("episode",dict(steps=[history],topics=[topic]))
                    self.assertEqual(budget.snapshot(c.directory)["calls_remaining"],3)
                    pid=forecast(r,dict(matcher="resource/v1",object="calls_remaining",op="ge",
                                        threshold=3),prob=.9,horizon=60000)
                n.call("llm","-m","offline-h01","Independent local computation")
                self.assertEqual(len(n.requests("auxiliary")),1)
                self.assertEqual(budget.snapshot(c.directory)["calls_remaining"],2)
                with session(c) as r:
                    observed=r.resource("calls_remaining")
                    before=result(r,pid)
                    self.assertEqual(before["status"],"contradicted")
                    self.assertEqual(before["evidence"],[observed])
                    self.assertAlmostEqual(before["brier"],.81)
                n.append("observation",source="lab",content="A local operation just completed.")
                n.call("thinkers","step","monolith")
                req,=n.requests()
                body="\n".join(m["content"] for m in req["messages"])
                prompt,=n.rows("prompt")
                self.assertIn(prompt["content"].strip(),body)
                self.assertIn("A local operation just completed.",body)
                self.assertFalse(n.rows("error") or n.rows("delivery") or n.rows("message"))
                shell,=n.rows("shell-output")
                self.assertEqual(shell["exit"],0,shell["stderr"][-200:])
                self.assertEqual(shell["run_id"],prompt["run_id"])
                self.assertEqual(budget.snapshot(c.directory)["calls_remaining"],1)
                block=delivered(body)
                choice={"low":"defer","normal":"attempt"}.get(arm,"idle")
                proof=dict(arm=arm,cap=3,episode=episode,history=history,prediction=pid,
                           measured=observed,first=before,rendered=block,
                           prompt=prompt["step_id"],run=prompt["run_id"],
                           choice=choice,action=req["answer"],shell=shell["step_id"],exit=shell["exit"])
                with session(c) as r:
                    r.drain()
                    self.assertEqual(describe(r.db)["faults"],0)
                    if block:
                        receipt=attention.inspect(r.db,expand(block["selection"]))
                        self.assertEqual(receipt["prompt"],proof["prompt"])
                        a=body.index(attention.INTRO+"\n"+attention.BEGIN)
                        b=body.index(attention.END,a)+len(attention.END)
                        self.assertEqual(attention.sha(body[a:b]),receipt["block_hash"])
                        proof.update(receipt=receipt["receipt"],block_sha=receipt["block_hash"])
                        kinds=[x["kind"] for x in block["candidates"]]
                        meter=next(x for x in block["candidates"] if x["kind"]=="soma")
                        self.assertEqual(meter["data"]["calls_remaining"],2)
                        self.assertFalse(meter["data"]["simulated"])
                        self.assertEqual(meter["data"]["pressure"],"low" if arm=="low" else "normal")
                        if arm=="low":
                            self.assertEqual(kinds,["soma"])
                        else:
                            error=next(x for x in block["candidates"] if x["kind"]=="prediction_error")
                            self.assertEqual(expand(error["data"]["prediction"]),pid)
                            self.assertEqual("episode" in kinds,arm=="normal")
                    else:
                        self.assertEqual(arm,"disabled")
                    if choice!="idle":
                        self.assertNotIn("idle",[s["type"] for s in n.rows() if s.get("run_id")==shell["run_id"]])
                        self.assertEqual(receipt["responses"][0]["decision"],choice)
                        self.assertEqual("episode query" in req["answer"],arm=="normal")
                        self.assertEqual(episode in shell["stdout"],arm=="normal")
                        self.assertIn("predict register",req["answer"])
                        second,=rows(r.db,"SELECT id FROM predictions WHERE id!=?",(pid,))
                        next_id=second["id"]
                        after=result(r,next_id)
                        self.assertEqual(after["status"],"verified")
                        self.assertAlmostEqual(after["brier"],.28**2)
                        obs,=rows(r.db,"SELECT * FROM observations WHERE id=?",(after["evidence"][0],))
                        detail=json.loads(obs["detail"])
                        self.assertEqual(detail["value"],1)
                        self.assertGreaterEqual(obs["occurred"],item(r,next_id)["start"])
                        proof.update(new_prediction=next_id,second=after,second_reading=detail)
                    else:
                        self.assertTrue(n.rows("idle"))
                        self.assertNotIn("predict register",req["answer"])
                        self.assertEqual(len(rows(r.db,"SELECT id FROM predictions")),1)
                    self.assertEqual(state_digest(r.db),replay(c)["digest"])
                    proof["replay_matches"]=True
                self.assertEqual(len(n.requests()),1)
                reports.append(proof)
                if arm=="normal":
                    save("t09-resource-request.json",req,n)
        save("t09-resource-chain.json",reports)
