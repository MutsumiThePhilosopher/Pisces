import importlib.util
import unittest


enabled = all(importlib.util.find_spec(x) for x in ("torch","safetensors","numpy"))
if enabled:
    import torch
    from .lexicon import Lexicon,shrink,directions
    from .familiar import Local,small_inputs,route,anchored,distribution_loss
    from .event_data import Batch
    from .slate import Resolver,Spec


@unittest.skipUnless(enabled,"torch + numpy + safetensors required")
class Familiar(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(38765)
        self.c = Spec(32,sketch=8,rank=12,hidden=16,depth=1)
        self.resolver = Resolver(self.c).requires_grad_(False).eval()
        self.resolver.memory.project.calibrate(torch.randn(42,4,32),torch.randn(22,4,32))
        matrix = directions(self.resolver.memory.project)
        self.codes,self.scale = shrink(torch.randn(127,32),matrix)
        self.lex = Lexicon(self.codes,self.scale,self.resolver.memory.project.center[:,0]@matrix)
        self.encoder = Local(self.c,12)
        self.ids = torch.tensor([[7,3,5],[6,8,-1],[9,10,11],[6,12,-1]])
        self.kind = torch.tensor([False,False,False,True])
        self.data = Batch(torch.tensor([[-1]*5+[0,1,2]]),torch.tensor([[0]*5+[1,41,25]]),
                          torch.tensor([[3]]),torch.tensor([[3]]),torch.tensor([[7]]),torch.ones(1,1,7))

    def test_small_only_and_large_only_are_disjoint(self):
        x = small_inputs(self.encoder,self.lex,self.ids,self.kind)
        h = torch.randn_like(x)
        independent = route(self.resolver,x,None,self.data,"independent")
        full = route(self.resolver,x,h,self.data,"all_large")
        a = route(self.resolver,x,h,self.data,"small_history")
        b = route(self.resolver,x,h,self.data,"small_question")
        self.assertTrue(torch.equal(a[0],independent[0]))
        self.assertTrue(torch.equal(a[1],full[1]))
        self.assertTrue(torch.equal(b[0],full[0]))
        self.assertTrue(torch.equal(b[1],independent[1]))
        self.assertEqual(tuple(a[0].shape),(1,self.c.slots,self.c.row))
        self.assertTrue(torch.equal(a[0][:,:,-2:],b[0][:,:,-2:]))
        self.assertFalse(a[0][:,:5].any())
        with self.assertRaises(ValueError):
            route(self.resolver,x,None,self.data,"small_history")

    def test_padding_and_question_do_not_change_prior(self):
        x = small_inputs(self.encoder,self.lex,self.ids,self.kind)
        pad = torch.full((4,5),-1)
        alt = torch.cat((self.ids,pad),1)
        alt[-1,0] = 17
        y = small_inputs(self.encoder,self.lex,alt,self.kind)
        torch.testing.assert_close(x[:-1],y[:-1])
        self.assertFalse(torch.allclose(x[-1],y[-1]))
        with self.assertRaises(ValueError):
            self.lex(torch.tensor([[1,-1,7]]),torch.tensor([False]))
        with self.assertRaises(ValueError):
            self.lex(torch.tensor([[len(self.codes)]]),torch.tensor([False]))

    def test_student_gradient_with_shared_frozen_decoder(self):
        x = small_inputs(self.encoder,self.lex,self.ids,self.kind)
        ref = torch.randn_like(x)
        raw = self.resolver(*route(self.resolver,x,None,self.data,"independent"))
        control = self.resolver(*route(self.resolver,x,ref,self.data,"all_large"))
        total = distribution_loss(raw,control)+anchored(self.resolver,x,ref)
        total.backward()
        for layer in (self.encoder.mix.weight,self.encoder.join[-1].weight):
            self.assertTrue(torch.isfinite(layer.grad).all() and layer.grad.norm()>0)
        self.assertTrue(all(t.grad is None for t in self.resolver.parameters()))
        self.assertTrue(all(t.grad is None for t in self.lex.buffers()))
