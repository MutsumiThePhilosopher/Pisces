"""Do relationships affect a single, causal, replayable prediction?"""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from . import optics,relation,relation_data,relation_fit,recall,world,world_fit


class Relations(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(892)
        base = world.World(world.Spec(width=12,slots=3,memory=4))
        self.net = relation.World(base,recall.Spec(size=5,width=12),
                                  relation.Spec(width=12,heads=2,neighbors=2))
        self.rgb = torch.randint(0,255,(2,6,100,160,3),dtype=torch.uint8)
        self.motor = torch.rand(2,5,7)
        self.dt = torch.full((2,),.12)

    def state(self,count=3):
        s = self.net.begin(self.net.expose(self.rgb[:,0]))
        for i in range(count):
            pred = self.net.forecast(s,self.motor[:,i],self.dt)
            values = optics.compare(self.rgb[:,i],self.rgb[:,i+1])
            s,_ = self.net.learn(s,pred,*values,self.net.expose(self.rgb[:,i+1]),self.dt)
        return s

    def test_joint_preserves_velocity_mixture(self):
        n = self.net
        s = self.state()
        pred = n.forecast(s,self.motor[:,3],self.dt)
        base = n.base.forecast(n.sensory(s),self.motor[:,3],self.dt)
        weights = pred.log_prior.exp().unflatten(1,(4,4)).sum(1)
        torch.testing.assert_close(weights,base.log_prior.softmax(1))
        torch.testing.assert_close(pred.mean()[:,:,1:3],base.mean()[:,:,1:3],atol=1.e-5,rtol=1.e-5)
        self.assertEqual(pred.log_prior.size(1),16)
        y,w = optics.compare(self.rgb[:,3],self.rgb[:,4])
        feedback = pred.compare(y,w,n.c.evidence)
        self.assertTrue(feedback.score.isfinite().all())
        (-feedback.score.mean()).backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in n.graph.layers.parameters()))

    def test_permutation_equivariance_and_masked_padding(self):
        n = self.net
        s = self.state()
        d = relation.measurements(n.index,s,self.motor[:,3],self.dt)
        active = n.graph(d)
        padded = relation_data.pad(dict(d),n.limit)
        padded["old"][:,:2] = 100
        padded["past"][:,:2] = 41
        extended = n.graph(padded)
        torch.testing.assert_close(active,extended[:,[0,3,4,5]])
        self.assertTrue(extended[:,1:3].isneginf().all())
        indices = [2,0,1]
        permuted = {k:v[:,indices] if k in ("age","past","old","now","change","present")
                    else v[:,indices][:,:,indices] if k=="separation" else v for k,v in d.items()}
        torch.testing.assert_close(n.graph(permuted),active[:,[0,3,1,2]])

    def test_prepared_data_match_real_time(self):
        n = self.net
        rgb = self.rgb.clone()
        x = relation_data.samples(n,rgb,self.motor,self.dt[:,None].expand(-1,5))
        rgb[:,4:] = 0
        other = relation_data.samples(n,rgb,self.motor,self.dt[:,None].expand(-1,5))
        for key,value in x.items():
            end = 4 if key in ("scores","target") else 6
            torch.testing.assert_close(value[:end],other[key][:end])
        with torch.no_grad():
            direct = n.forecast(self.state(),self.motor[:,3],self.dt)
            y,w = optics.compare(self.rgb[:,3],self.rgb[:,4])
            scores = direct.compare(y,w,n.c.evidence).score
            _,check = relation_fit.evaluate(n.graph,{k:v[4:6].clone() for k,v in x.items()})
            torch.testing.assert_close(scores,check[:,1])

    def test_ablation_and_reload(self):
        n = self.net
        d = relation.measurements(n.index,self.state(),self.motor[:,3],self.dt)
        local = relation.Graph(replace(n.graph.c,look_back=False),n.c.width)
        off = dict(d,now=torch.zeros_like(d["now"]))
        self.assertTrue(torch.equal(local(d),local(off)))
        self.assertFalse(torch.equal(n.graph(d),n.graph(off)))
        with TemporaryDirectory() as folder:
            name = Path(folder)/"graph.safetensors"
            info = relation_fit.save(n,name,"demo",{})
            loaded,metadata = world_fit.load(name)
            self.assertEqual(metadata["digest"],info["digest"])
            torch.testing.assert_close(loaded.graph(d),n.graph(d))


if __name__=="__main__":
    unittest.main()
