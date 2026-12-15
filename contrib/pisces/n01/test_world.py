"""Structural tests. No desktop handles or trained models."""
import unittest

import torch

from . import optics,world


class Measurements(unittest.TestCase):
    def test_full_two_dimensional_displacement(self):
        r = torch.zeros((1,30,40,3),dtype=torch.uint8)
        gen = torch.Generator().manual_seed(401)
        r[0,10:20,10:20] = torch.randint(25,250,(10,10,3),generator=gen,dtype=r.dtype)
        m,w = optics.compare(r,r.roll((4,-7),(1,2)))
        self.assertGreater(float(w[0,5,1]),.95)
        torch.testing.assert_close(m[0,5,1:3]/4,torch.tensor([-.175,4/30]))
        a,b = optics.compare(r,r)
        self.assertEqual(a[...,0].max(),0)
        self.assertEqual(b[...,1:3].sum(),0)
        self.assertEqual(optics.expose(r).shape,(1,12,26))

    def test_sparse_comparison_preserves_all_observable_motion(self):
        gen = torch.Generator().manual_seed(704)
        r = torch.randint(0,256,(1,100,160,3),generator=gen,dtype=torch.uint8)
        for i in (0,1,16,23,160):
            image = r.clone()
            for j in range(i):
                top,left = j//16*10,(j%16)*10
                image[:,top:top+10,left:left+10] = r[:,20:30,70:80]
            a,b = optics.compare(r,image)
            x,y = optics.compare(r,image,weighted_only=True)
            self.assertTrue(torch.equal(b,y))
            self.assertTrue(torch.equal(a*b,x*y))

    def test_coverage(self):
        a = torch.zeros(2,20,50,3,dtype=torch.uint8)
        b = torch.full_like(a,215)
        movement,weight = optics.compare(a,b)
        self.assertEqual(movement[...,0].min(),1)
        self.assertEqual(weight[...,1:3].max(),0)
        self.assertEqual(weight[...,-1].min(),1)
        with self.assertRaises(ValueError):
            optics.expose(b.float())


class SharedState(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(74011)
        self.agent = world.World(world.Spec(features=9,response=5,action=6,width=16))
        self.a = torch.randn(3,6)
        self.frame = torch.rand(3,12,9)
        self.b = self.agent.begin(self.frame)
        self.held = torch.tensor([.12,.5,.054])
        self.y = torch.rand(3,12,5)
        self.w = torch.rand_like(self.y)

    def test_relabeling_location_order_and_competing_slots(self):
        net = self.agent
        shuffle = torch.randperm(12)
        baseline = net.forecast(self.b,self.a,self.held)
        other = net.begin(self.frame[:,shuffle])
        other = world.State(other.field,other.background,other.objects[:,torch.randperm(6)],other.belief)
        proposal = net.forecast(other,self.a,self.held)
        torch.testing.assert_close(baseline.mean()[:,shuffle],proposal.mean())
        for size in (1,5,11):
            selected = shuffle[:size]
            sub = net.forecast(self.b,self.a,self.held,selected)
            torch.testing.assert_close(sub.mean(),baseline.subset(selected).mean())

    def test_no_effect_until_evidence(self):
        net = self.agent
        before = net.forecast(self.b,self.a,self.held)
        for _ in range(5):
            fake = net.forecast(self.b,self.a.neg(),self.held)
            fake.compare(self.y,self.w,16)
        self.assertTrue(torch.equal(before.mean(),net.forecast(self.b,self.a,self.held).mean()))
        invisible = before.compare(self.y,torch.zeros_like(self.w),16)
        torch.testing.assert_close(invisible.posterior,before.log_prior)
        torch.testing.assert_close(invisible.information,torch.zeros(3),atol=1.e-5,rtol=0)
        subset = before.subset(torch.tensor([3]))
        with self.assertRaises(ValueError):
            net.learn(self.b,subset,self.y,self.w,self.frame,self.held)

    def test_unobserved_values_cannot_move_the_posterior(self):
        net = self.agent
        pred = net.forecast(self.b,self.a,self.held)
        w = self.w.clone()
        w[:,5:] = 0
        other = self.y.clone()
        other[:,5:] = -.21
        states = [net.learn(self.b,pred,value,w,self.frame,self.held) for value in [self.y,other]]
        for k in vars(self.b):
            torch.testing.assert_close(getattr(states[0][0],k),getattr(states[1][0],k))
        torch.testing.assert_close(states[0][1].score,states[1][1].score)

    def test_gradients_through_real_history(self):
        brain = self.agent
        field = self.frame.clone().requires_grad_()
        initial = brain.begin(field)
        p = brain.forecast(initial,self.a,self.held)
        new_view = torch.rand(3,17,9)
        next_step,seen = brain.learn(initial,p,self.y,self.w,new_view,self.held)
        future = brain.forecast(next_step,self.a+1,self.held)
        future.mean().sum().backward()
        self.assertTrue(bool((seen.information>=-1.e-6).all()))
        self.assertGreater(float(field.grad.abs().sum()),0)
        for param in (brain.seeds,brain.links.weight,brain.adapt.weight,brain.hypotheses):
            self.assertGreater(float(param.grad.abs().sum()),0)
        self.assertEqual(future.center.shape,(3,4,17,4))

    def test_write_cut_is_local_and_differentiable(self):
        net = world.World(world.Spec(features=9,response=5,action=6,width=16,memory=8))
        state = net.begin(self.frame)
        prediction = net.forecast(state,self.a,self.held)
        args = (state,prediction,self.y,self.w,self.frame,self.held)
        revised,_ = net.learn(*args)
        fixed,_ = net.learn(*args,write=False)
        for k in ("field","background","objects","belief"):
            torch.testing.assert_close(getattr(revised,k),getattr(fixed,k))
        self.assertEqual(float(fixed.fast.abs().sum()),0)
        self.assertGreater(float(revised.fast.detach().abs().sum()),0)
        net.forecast(revised,self.a,self.held).mean().sum().backward()
        for param in (net.write_key.weight,net.rate.weight,net.read_gate.weight):
            self.assertGreater(float(param.grad.abs().sum()),0)
        missing,_ = net.learn(state,prediction,self.y,torch.zeros_like(self.w),self.frame,self.held)
        torch.testing.assert_close(missing.fast,state.fast)


if __name__=="__main__":
    unittest.main()
