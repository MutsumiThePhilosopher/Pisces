"""Causal, limited, and retractable experience conditioning."""
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from . import recall,recall_fit,world_fit,world
from .__main__ import Session,playback
from .basis import Atom,Cut,Record,Support
from .test_world_loop import Trace,example
from .world_loop import Condition


class Recall(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(718)
        base = world.World(world.Spec(width=16,memory=9)).requires_grad_(False)
        self.net = recall.World(base,recall.Spec(size=3,width=12)).eval()
        self.cmd = torch.rand(2,6,7)
        self.img = torch.randint(0,256,(2,7,100,160,3),dtype=torch.uint8)
        self.dt = torch.full((2,6),.1)

    def test_key_and_value_causality(self):
        net = self.net
        state = net.begin(net.expose(self.img[:,0]))
        data = recall_fit.components(net,self.img,self.cmd,self.dt)
        with torch.no_grad():
            offline = recall_fit.table(net.index,data)
        shuffled = dict(data,keys=data["keys"].clone(),cmd=self.cmd.clone())
        shuffled["keys"][:,4:] = 0.
        shuffled["cmd"][:,4:] = 0.
        with torch.no_grad():
            self.assertTrue(torch.equal(offline[:,:4],recall_fit.table(net.index,shuffled)[:,:4]))
        from .optics import compare
        for t in range(6):
            prediction = net.forecast(state,self.cmd[:,t],self.dt[:,t])
            weights = prediction.log_prior.exp()
            torch.testing.assert_close(weights.sum(1),torch.ones(2))
            mass = torch.cat([weights[:,:4].sum(1,keepdim=True),weights[:,4:]],1)
            last = min(t,3)
            allowed = [0]+list(range(4-last,4))
            torch.testing.assert_close(mass,offline[:,t,allowed].exp())
            obs,mask = compare(self.img[:,t],self.img[:,t+1])
            state,_ = net.learn(state,prediction,obs,mask,net.expose(self.img[:,t+1]),self.dt[:,t])
            self.assertEqual(state.keys.shape[1],min(t+1,3))
        self.assertEqual(self.net.footprint(state),2*3*4*(12+7+160*28))

    def test_compatibility_and_revision(self):
        with TemporaryDirectory() as d:
            path = Path(d)/"actor.safetensors"
            record = recall_fit.save(self.net,path,"parent",{})
            net,info = world_fit.load(path)
        self.assertEqual(info["digest"],record["digest"])
        s = Session(net,info["digest"])
        trace = Trace()
        def send(*args):
            record = trace.append("input",list(args))
            return trace.append("output",s(record))
        send("begin",example())
        a = Atom("describes",("view","owner"))
        send("evidence",asdict(Record("unit","report",1,("self",),"report",reasons=(Support(a,1),))))
        for i in range(3):
            action = self.cmd[0,i].tolist()
            terms = [asdict(Condition(a,1))] if i==1 else []
            ticket = send("predict",[action],.1,[],terms)["ticket"]
            send("release",ticket,0)
            send("receipt",ticket,action,example(),.11)
        self.assertEqual(s.owner.current.keys.size(1),3)
        earlier = s.owner.current.commands
        cut = Record("cancel","correction",8,("self",),"receipt",cuts=(Cut("report"),))
        send("evidence",asdict(cut))
        self.assertEqual(s.owner.current.keys.size(1),2)
        torch.testing.assert_close(s.owner.current.commands,earlier[:,[0,2]])
        restored,_ = playback(net,info["digest"],trace)
        self.assertEqual(restored.status(),s.status())
        self.assertEqual(restored.status()["received"],3)

    def test_practice_cannot_change_base(self):
        x = recall_fit.components(self.net,self.img,self.cmd,self.dt)
        data = {k:v.clone() for k,v in x.items()}
        loss = recall_fit.loss(self.net,data)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(all(p.grad is None for p in self.net.base.parameters()))
        self.assertGreater(sum(p.grad.abs().sum() for p in self.net.index.look.parameters()),0.)


if __name__=="__main__":
    unittest.main()
