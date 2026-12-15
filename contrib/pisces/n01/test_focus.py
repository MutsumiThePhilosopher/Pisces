"""Full visible inputs, temporal credit, and no alternate action as evidence."""
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from . import focus,focus_fit,optics,recall,recall_check,relation_contrast as contrast,world,world_fit
from .__main__ import Session,playback
from .basis import Atom,Cut,Record,Support
from .test_world_loop import Trace,example
from .world_loop import Condition


class VisualSelection(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4671)
        self.n = focus.World(world.World(world.Spec(width=12,slots=3,memory=4)),recall.Spec(size=3))
        self.rgb = torch.randint(0,255,(2,6,100,160,3),dtype=torch.uint8)
        self.motor = torch.rand(2,5,7)
        self.dt = torch.full((2,),.12)

    def test_different_proposals_cannot_enter_future_keys(self):
        earlier = self.motor[:,:3]
        now = self.motor[:,3].clone()
        now[:,5:7] = 0.
        q = contrast.alternative(now,earlier)
        self.assertTrue(torch.equal(q[:,2:4],-now[:,2:4]))
        now[:,2:4] = 0.
        z = contrast.alternative(now,earlier)
        self.assertTrue(((z[:,None]==earlier).all(2)).any(1).all())
        alternatives = self.motor[:,1:].transpose(0,1).flatten(0,1)
        pairs = torch.stack([alternatives,alternatives.flip(0)],1)
        first = focus_fit.regions(self.rgb,self.motor,pairs,3)
        pairs[:,1] = 0
        self.rgb[:,-1] = 0
        second = focus_fit.regions(self.rgb,self.motor,pairs,3)
        torch.testing.assert_close(first[:,0],second[:,0])
        torch.testing.assert_close(first[:,2:],second[:,2:])
        self.assertFalse(torch.equal(first[:,1],second[:,1]))

    def test_training_weights_equal_the_live_prediction(self):
        n = self.n
        with torch.no_grad():
            n.index.look.profile.normal_()
        cmd = self.motor[:,1:].transpose(0,1).flatten(0,1)
        pairs = torch.stack([cmd,cmd.flip(0)],1)
        pixels = focus_fit.regions(self.rgb,self.motor,pairs,n.limit)
        state = n.begin(n.expose(self.rgb[:,0]))
        for t,act in enumerate(self.motor.unbind(1)):
            pred = n.forecast(state,act,self.dt)
            if t:
                z = min(n.limit,t)
                now = slice(2*(t-1),2*t)
                past = torch.zeros(2,2,n.limit,7)
                past[:,:,-z:] = state.commands[:,None]
                mask = torch.zeros(past.shape[:3],dtype=torch.bool)
                mask[:,:,-z:] = True
                mass = focus_fit.estimate(n.index,pixels[now],pairs[now],past,mask)
                observed = pred.log_prior.exp().unflatten(1,(1+z,n.c.branches)).sum(2)
                subset = [0]+list(range(1+n.limit-z,1+n.limit))
                torch.testing.assert_close(mass[:,0,subset].exp(),observed)
            state,_ = n.learn(state,pred,*optics.compare(self.rgb[:,t],self.rgb[:,t+1]),
                              n.expose(self.rgb[:,t+1]),self.dt)
        self.assertEqual(n.footprint(state),2*3*18140)
        self.assertEqual(recall_check.lookup(n,state,state.field[:,None],self.motor)[1].tolist(),[[2],[2]])

    def test_attention_can_learn_before_discretization(self):
        index = self.n.index
        index.look.count = 288
        pixels = torch.randn(4,5,1,12,24)
        scores = focus_fit.estimate(index,pixels,torch.rand(4,2,7),torch.rand(4,2,3,7),
                                   torch.ones(4,2,3,dtype=torch.bool))
        (-scores[:,:,2].mean()).backward()
        self.assertGreater(index.look.profile.grad.abs().sum(),0.)
        self.assertTrue(torch.isfinite(index.look.profile.grad).all())

    def test_same_actor_retraction_and_replay(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/"test.safetensors"
            digest = focus_fit.save(self.n,path,{},"parent")["digest"]
            agent,_ = world_fit.load(path)
        session = Session(agent,digest)
        trace = Trace()
        def send(*event):
            r = trace.append("input",list(event))
            return trace.append("output",session(r))
        send("begin",example())
        gate = Atom("relation",("a","b"))
        send("evidence",asdict(Record("x","input",1,("self",),"report",reasons=(Support(gate,1),))))
        for i in range(3):
            command = self.motor[0,i].tolist()
            required = [asdict(Condition(gate,1))] if i==1 else []
            ticket = send("predict",[command],.12,[],required)["ticket"]
            send("release",ticket,0)
            send("receipt",ticket,command,example(),.12)
        send("evidence",asdict(Record("y","fix",10,("self",),"receipt",cuts=(Cut("input"),))))
        self.assertEqual(session.owner.current.keys.size(1),2)
        restored,_ = playback(agent,digest,trace)
        self.assertEqual(restored.status(),session.status())
        self.assertEqual(session.status()["received"],3)


if __name__=="__main__":
    unittest.main()
