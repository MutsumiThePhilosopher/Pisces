"""Goal references can be withdrawn without rewriting the physical experience."""
from dataclasses import asdict
import json
import unittest

import torch

from . import focus,recall,remembered,world
from .__main__ import Session,playback
from .basis import Atom,Cut,Record,Support
from .interpretation import Scope
from .test_interpretation import Fixed
from .test_world_loop import Trace,example


class Reference(unittest.TestCase):
    def send(self,*row):
        return self.trace.append("output",self.agent(self.trace.append("input",list(row))))

    def write(self,key,kind,body="",claims=(),cuts=()):
        return self.send("evidence",asdict(Record(key,key,3,("self",),kind,body,claims,cuts)))

    def visit(self,action):
        t = self.send("predict",[action],.12)["ticket"]
        self.send("release",t,0)
        self.send("receipt",t,action,self.image,.15)
        return "physical:"+t

    def setUp(self):
        torch.manual_seed(353)
        self.net = focus.World(world.World(world.Spec(width=12,memory=6)),recall.Spec(size=3))
        self.reader = Fixed((.05,.9,.05))
        self.trace = Trace()
        self.agent = Session(self.net,"demo",reader=self.reader)
        self.image = example()
        self.send("begin",self.image)
        self.moves = [[x,.5,0.,0.,1.,0.,0.] for x in (.15,.85)]
        names = ("violet","sky")
        self.subjects = tuple(Atom("wanted",(n,)) for n in names)
        self.write("roster","observation",Scope(names,self.subjects,8,(.5,.5)).encode())
        self.refs = []
        for label,command in zip(names,self.moves):
            uid = self.visit(command)
            self.refs.append(uid)
            self.write(label,"observation",json.dumps(dict(subject=label,receipt=uid)))
        self.write("report","report","an update")
        self.send("interpret","reading",4,"report","roster","which?")
        self.labels = list(reversed(names))

    def locate(self,t,source="reading"):
        return self.send("locate",t,"roster",self.labels,source,.1,1.)

    def test_another_goal_not_another_world(self):
        origin = self.send("status")
        old = self.send("predict",self.moves,.12)
        t = old["ticket"]
        q = self.locate(t)
        self.assertEqual(q["status"],"tentative")
        self.assertEqual(q["references"],tuple(self.refs))
        self.assertEqual(q["selected"],1)
        self.assertEqual(self.send("status")["state"],origin["state"])
        updated = self.write("confirmed","receipt",claims=(Support(self.subjects[0],1),))
        self.assertIsNone(updated["ticket"])
        with self.assertRaises(ValueError):
            self.agent(["release",t,1])
        new = self.send("predict",self.moves,.12)
        self.assertEqual(new["forecasts"],old["forecasts"])
        check = self.locate(new["ticket"],None)
        self.assertEqual(q["conditional"],check["conditional"])
        self.assertEqual(check["selected"],0)
        restored,_ = playback(self.net,"demo",self.trace,reader=self.reader)
        self.assertEqual(restored.status(),self.send("status"))

    def test_retired_annotation_and_observation_in_flight(self):
        t = self.send("predict",self.moves,.12)["ticket"]
        self.locate(t)
        self.assertEqual(self.write("elsewhere","observation","unrelated")["ticket"],t)
        self.assertIsNone(self.write("withdrawn","receipt",cuts=(Cut("report"),))["ticket"])
        t = self.send("predict",self.moves,.12)["ticket"]
        self.locate(t,None)
        self.send("release",t,0)
        self.assertEqual(self.write("rename","receipt",cuts=(Cut("sky"),))["ticket"],t)
        self.send("receipt",t,self.moves[0],self.image,.11)
        self.assertEqual(self.send("status")["received"],3)
        t = self.send("predict",self.moves,.12)["ticket"]
        with self.assertRaises(ValueError):
            self.agent(["locate",t,"roster",self.labels,None,0.,1.])

    def test_eviction_is_not_a_negative(self):
        self.visit(self.moves[0])
        self.visit(self.moves[1])
        self.assertNotIn(self.refs[0],remembered.retained(self.agent.owner))
        q = self.locate(self.send("predict",self.moves,.12)["ticket"])
        self.assertEqual(q,dict(status="outside_memory",selected=None))
        self.assertIsNone(self.send("status")["ticket"])
        self.assertIsNotNone(self.send("occurrence",self.refs[0],"self",None))

    def test_conflicting_claims_do_not_authorize_a_choice(self):
        self.write("two","receipt",claims=tuple(Support(v,1) for v in self.subjects))
        q = self.locate(self.send("predict",self.moves,.12)["ticket"])
        self.assertEqual(q,dict(status="inconsistent",selected=None))

    def test_ordinary_and_joint_marginal_agree(self):
        for repeat in (1,4):
            p = torch.tensor([[.35,.1,.12,.13,.2,.1]])
            if repeat==4:
                p = torch.cat((p[:,:4],p[:,4:].repeat_interleave(4,1)/4),1)
            marks = world.Prediction(p.log(),None,None,None,None)
            mass = remembered.component_mass(marks,2,4).exp()
            torch.testing.assert_close(mass,torch.tensor([.7,.2,.1]))


if __name__=="__main__":
    unittest.main()
