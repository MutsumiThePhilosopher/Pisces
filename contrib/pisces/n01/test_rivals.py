"""Evidence follows visible text and order, not the examiner's labels."""
import importlib.util
import unittest


enabled = all(importlib.util.find_spec(k) for k in ("torch","numpy","safetensors"))
if enabled:
    import torch
    from .rival_scene import dialogues
    from .rivals import Rivals,previous
    from .rival_practice import vary
    from .scan_binding import survival
    from .slate import Spec, Resolver
    from .texture import decorate,fingerprint


@unittest.skipUnless(enabled,"optional scientific packages")
class RivalTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(419)
        self.spec = c = Spec(128)
        self.old = Resolver(c).eval().requires_grad_(False)
        self.new = Rivals(c).eval()
        self.state = torch.randn(3,c.slots,c.row)
        self.state[:,:,-2] = torch.arange(c.slots).flip(0).float()
        self.state[:,:,-1] = 1.
        self.state[0,:3,-1] = 0.
        self.q = torch.randn(3,2,c.row-2)

    def test_padding_irrelevant_and_two_later_requests_are_independent(self):
        z = self.new(self.old,self.state,self.q)
        saved = self.state.clone()
        saved[0,:3,:-2] += 5.
        one = self.new(self.old,saved,self.q[:,1:])
        torch.testing.assert_close(z.context[:,1:],one.context)
        self.assertTrue((one.scores[0,0,:3]<-1.e3).all())
        self.assertTrue(torch.isfinite(one.context).all())

    def test_history_cut_has_no_value_and_total_time_shift_preserves_relative_signal(self):
        a = self.new(self.old,self.state,self.q,history=False)
        self.assertEqual(int(torch.count_nonzero(a.context)),0)
        b = self.new(self.old,self.state,self.q)
        shifted = self.state.clone()
        shifted[:,:,-2] += 300
        torch.testing.assert_close(b.context,self.new(self.old,shifted,self.q).context)
        value = previous(self.old,self.state,self.q)
        self.assertTrue((value.scores.argmax(-1)==self.spec.slots-1).all())

    def test_temporal_orientation_is_a_learned_comparison(self):
        signal = torch.zeros(1,1,3,1+3*self.new.heads)
        signal[...,1+2*self.new.heads:] = 1
        values = torch.tensor([[8.,2.,0.]])
        valid = torch.ones(1,3,dtype=torch.bool)
        s = self.new.compare(signal,valid,values)
        self.assertEqual(int(s.argmax()),0)
        self.assertEqual(int(self.new.compare(-signal,valid,values).argmax()),2)
        neutral = self.new.compare(signal,valid,values,temporal=False)
        self.assertTrue((neutral==neutral[0,0,0]).all())

    def test_surface_replaces_keys_but_keeps_one_bounded_value(self):
        x = self.q[:,0]
        for method in ("short","mixed","surface"):
            y = decorate(x,["活动安排","纸质书","🌱"],self.spec,method)
            self.assertEqual(y.shape,x.shape)
            self.assertTrue(torch.isfinite(y).all())
            self.assertTrue(torch.equal(y[:,-self.spec.rank:],x[:,-self.spec.rank:]))
        torch.testing.assert_close(fingerprint("Hello",96,2),fingerprint("HELLO",96,2))

    def test_interleaved_messages_and_deferred_queries(self):
        rows = list(dialogues("dev",2173,128))
        changed = [item for item in rows if item.changed!=-1]
        self.assertTrue(any(r.final_relevant for r in changed))
        self.assertTrue(any(not r.final_relevant for r in changed))
        for row in rows:
            events,qs = row.visible()
            self.assertLessEqual(len(events),8)
            self.assertEqual(len(qs),6)
            self.assertTrue(all(type(t)==str and type(dt)==int for t,dt in events))
            for i,query in enumerate(row.queries):
                self.assertEqual(row.messages[row.positions[i]].group,query.group)
                self.assertEqual(row.targets[i],row.messages[row.positions[i]].day)

    def test_two_directional_gates_match_an_explicit_scan(self):
        logits = torch.randn(3,2,8)
        keep = self.state[:,:,-1].bool()
        out = survival(logits,keep).exp()
        x = logits.sigmoid()*keep[:,None]
        for j in range(2):
            p = x.clone()
            order = list(range(8))
            if j:
                order.reverse()
            left = torch.ones_like(x[:,:,0])
            for k in order:
                p[:,:,k] *= left
                left *= 1.-x[:,:,k]
            torch.testing.assert_close(out[:,:,j],p/p.sum(-1,keepdim=True))
        neutral = survival(logits,keep,ordered=False)
        torch.testing.assert_close(neutral[:,:,0],neutral[:,:,1])

    def test_paraphrases_keep_the_speaker_target_and_order(self):
        examples = list(dialogues("fit",69,24,curriculum=True))
        amended = list(vary(examples,129,probability=1.))
        self.assertNotEqual(amended,examples)
        for a,b in zip(examples,amended,strict=True):
            self.assertEqual((a.targets,a.positions,a.queries),(b.targets,b.positions,b.queries))
            for before,after in zip(a.messages,b.messages,strict=True):
                self.assertEqual((before.group,before.role,before.dt,before.day),
                                 (after.group,after.role,after.dt,after.day))
