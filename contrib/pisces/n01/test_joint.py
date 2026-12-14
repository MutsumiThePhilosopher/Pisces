"""Tests use random frozen readers, no private material and no model download."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from . import inquiry,joint,joint_world
from .discovery_tools import Probe
from .joint_live import Bundle,Condition,Resident
from .relay import Models
from .slate import Resolver,Spec


class Surface:
    def __init__(self):
        self.decoder = Resolver(Spec(12)).eval().requires_grad_(False)

    def vector(self,items,question=False):
        return torch.stack([torch.randn(512,generator=torch.Generator().manual_seed(
            sum(x.encode())+int(question))) for x in items])


def fixture():
    torch.manual_seed(461)
    reader = Surface()
    models = Models(reader,None,None,None,"7"*64)
    observer = inquiry.Filter().eval().requires_grad_(False)
    workspace = joint.Workspace(reader.decoder.c).eval().requires_grad_(False)
    def arrivals(queries):
        return torch.stack([torch.tensor([.13,.21,.54,.84,.73,.49,.5]).roll(i%3)
                            for i,_ in enumerate(queries)])
    return Bundle(models,arrivals,observer,torch.rand(256,7)*.94+.03,workspace,models.contract)


METHODS = [["album/item.txt","*.txt"],["album/item.txt","**/*.txt"]]


def prepare(pack,**kwargs):
    actor = Resident(pack,Condition(cost_sensitive=False,**kwargs))
    actor.notice(1,"小组在周一。",1.)
    actor.notice(2,"共享目录里有新通知。",1.,True)
    return actor


class JointTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.pack = fixture()

    def test_real_workflow_and_no_duplicate(self):
        a = prepare(self.pack)
        plan = a.seek(METHODS,.2)
        self.assertIn(plan["index"],(0,1))
        self.assertEqual(a.delivered(plan["serial"],True,.1,3,"通知说改成周五。"),"read")
        before = a.signature()
        self.assertEqual(a.delivered(plan["serial"],True,0.,3,"通知说改成周五。"),"obsolete")
        self.assertEqual(before,a.signature())
        old = a.life.recall()
        self.assertEqual([m.event for m in old.marks],[1,2])
        self.assertEqual(a.life.marks[-1].source,"receipt")
        order = a.begin("现在周几？")
        actions = []
        commit = lambda channel,page:actions.append((channel,page)) or True
        self.assertTrue(a.release(order["serial"],commit))
        self.assertIsNone(a.release(order["serial"],commit))
        self.assertEqual(actions,[(0,order["primary"]["page"])])
        self.assertEqual(a.signature()["last"],order["working"])
        token = order["serial"]
        with self.assertRaises(PermissionError):
            a.begin("先前安排在哪天？")
        selected = order["primary"]["page"]<7
        response = (selected,0 if selected else None)
        self.assertEqual(a.observed_page(token,*response)["applied"],selected)
        self.assertIsNone(a.observed_page(token,*response))
        self.assertEqual(a.completed,1)

    def test_outcome_cannot_rewrite_prior_knowledge(self):
        a = prepare(self.pack)
        order = a.begin("周几？")
        a.release(order["serial"],lambda *_:True)
        if order["primary"]["page"]==7:
            with self.assertRaises(ValueError):
                a.observed_page(order["serial"],True,0)
        else:
            with self.assertRaises(ValueError):
                a.observed_page(order["serial"],False,None)
        a.notice(6,"还有一份新通知。",.1)
        opened = order["primary"]["page"]<7
        earlier = a.life.digest()
        report = a.observed_page(order["serial"],opened,1 if opened else None)
        self.assertTrue(report["stale"])
        self.assertIsNone(a.loop.published)
        self.assertEqual(earlier,a.life.digest())

    def test_standalone_reading_and_proposal_cannot_skip_owner(self):
        a = prepare(self.pack)
        self.assertIsNone(a.observed_page(1,True,1))
        with self.assertRaises(PermissionError):
            a.consequence([1])
        a.step(.2)
        original = a.tool.clone()
        a.begin("今天看什么？")
        a.step(61.)
        self.assertIsNone(a.release(1,lambda *_:self.fail("late worker")))
        self.assertTrue(torch.equal(a.tool,original))

    def test_withdrawal_and_newer_observation_cancel(self):
        for kind in ("expiry","correction","withdraw"):
            a = prepare(self.pack)
            order = a.seek(METHODS,.01)
            if kind=="expiry":
                a.step(5.1)
            elif kind=="correction":
                a.notice(3,"临时改到周四。",.1)
            else:
                a.revoke(3)
            saved = a.signature()
            self.assertEqual(a.delivered(order["serial"],True,0.,4,"过时"),"obsolete")
            self.assertEqual(saved,a.signature())
        a = prepare(self.pack)
        result = a.begin("原来周几？")
        self.assertFalse(a.notice(1,"小组在周一。",.1))
        self.assertTrue(a.valid(a.current))
        a.notice(4,"补充通知。",.2)
        self.assertIsNone(a.release(result["serial"],lambda *_:self.fail("stale")))
        result = a.begin("现在周几？")
        a.revoke(5)
        self.assertIsNone(a.release(result["serial"],lambda *_:self.fail("withdrawn")))

    def test_probe_is_not_calendar_content(self):
        a = prepare(self.pack,research="forced")
        old = a.tool.clone()
        question = a.investigate(METHODS,0)
        self.assertIsNotNone(question)
        with self.assertRaises(ValueError):
            a.delivered(question["serial"],True,0.,7,"日程")
        self.assertEqual(a.delivered(question["serial"],True,.1),"observed")
        self.assertFalse(torch.equal(a.tool,old))
        self.assertEqual(len(a.life.marks),2)
        with self.assertRaises(PermissionError):
            a.investigate(METHODS,0)
        outcome = a.seek(METHODS,.1)
        self.assertEqual(a.delivered(outcome["serial"],None,1.),"timeout")
        self.assertEqual(a.receipts,1)

    def test_cold_request_has_no_original_text(self):
        a = prepare(self.pack)
        seat = a.seek(METHODS,.1)
        a.step(.2)
        with TemporaryDirectory() as directory:
            key = Path(directory)/"case"
            digest = a.checkpoint(key)
            for item in key.iterdir():
                self.assertNotIn("共享目录里有新通知".encode(),item.read_bytes())
                self.assertNotIn(b"album/item.txt",item.read_bytes())
            b = Resident.recover(self.pack,key,digest)
            self.assertEqual(a.signature(),b.signature())
            for person in (a,b):
                person.delivered(seat["serial"],True,.2,5,"手工课在周五。")
            self.assertEqual(a.signature(),b.signature())
            self.assertEqual(a.begin("安排在哪天？"),b.begin("安排在哪天？"))
            with self.assertRaises(ValueError):
                Resident.recover(replace(self.pack,signature="f"*64),key,digest)
            with self.assertRaises(ValueError):
                Resident.recover(self.pack,key,"0"*64)

    def test_shared_observer_replays_the_fitted_path(self):
        frame = [["x.txt","*.txt",i%3==2,i==14] for i in range(16)]
        a = Resident(self.pack)
        a.practice(frame)
        values = self.pack.predict([Probe(*r[:2]) for r in frame])[None]
        out = self.pack.observer.read(values,torch.tensor([[r[2] for r in frame]]))
        torch.testing.assert_close(a.tool,out[:,-1])
        b = prepare(self.pack,broadcast=False)
        self.assertEqual(int(b.think(["日期？"]).context.count_nonzero()),0)

    def test_witness_change_preserves_actual_appointment(self):
        for i in range(40):
            s = joint_world.story("dev",4751+i,"ordinary")
            o = s.swap()
            self.assertEqual(s.before,o.before)
            self.assertEqual(s.prompts,o.prompts)
            self.assertEqual(s.facts()[:2],o.facts()[:2])
            self.assertEqual(s.facts()[2:4],o.facts()[2:4][::-1])
            self.assertEqual(s.other,o.other)
            self.assertEqual(o.swap(),s)
        item = joint_world.file_history("dev",77)
        with joint_world.Cabinet(s,item,1) as case:
            found,contents = case.open(1)
            self.assertEqual(contents,s.attachment if found else None)
            with self.assertRaises(PermissionError):
                case.open(0)
            case.post()
            self.assertEqual(case.readership(),s.after)
            self.assertEqual(case.confirm(),s.facts())


if __name__=="__main__":
    unittest.main()
