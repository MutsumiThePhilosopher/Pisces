"""Causal control tests using a tiny CPU transformer. Real model checks are separate."""
import importlib.util
from types import SimpleNamespace
import unittest

from .schedule import DAYS, IDENTITIES, evaluation, training

if importlib.util.find_spec("torch"):
    import torch
    from .bridge import Bridge, Layout


class Calendar(unittest.TestCase):
    def test_pair_and_cold_names(self):
        self.assertEqual(len({n for share in IDENTITIES.values() for n in share}),
                         sum(len(share) for share in IDENTITIES.values()))
        planned = list(training(777,50))
        self.assertEqual(planned,list(training(777,50)))
        for left,right in planned+list(evaluation("test")):
            self.assertEqual(left.question,right.question)
            self.assertEqual(left.options,right.options)
            self.assertNotEqual(left.truth,right.truth)
            self.assertNotEqual(left.notice,right.notice)
            for episode in [left,right]:
                observed = [episode.open(i) for i in range(2)]
                self.assertEqual(sum(x["returned"] for x in observed),1)
                self.assertEqual(next(x["applied"] for x in observed if x["returned"]),DAYS[episode.truth])

    def test_different_questions_after_same_notice(self):
        tasks = {}
        for pair in evaluation("dev"):
            for item in pair:
                tasks.setdefault(item.notice,set()).add(item.latest)
        self.assertTrue(all(s=={0,1} for s in tasks.values()))


@unittest.skipUnless(importlib.util.find_spec("torch"),"torch required")
class Coupling(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(217)
        self.c = Layout(hidden=32,width=16,slots=6,read=4,write=4,heads=2,scale=.3)
        self.bridge = Bridge(self.c)
        layer = torch.nn.TransformerEncoderLayer(32,4,64,batch_first=True,dropout=0.).requires_grad_(False)
        self.calls = []
        def language(inputs_embeds,past_key_values,use_cache,return_dict):
            self.assertIsNone(past_key_values)
            self.assertFalse(use_cache)
            self.calls.append(inputs_embeds.shape[1])
            n = inputs_embeds.shape[1]
            causal = torch.ones(n,n,dtype=torch.bool).triu(1)
            hidden = layer(inputs_embeds,src_mask=causal)
            return SimpleNamespace(last_hidden_state=hidden,past_key_values=None)
        self.lang = language
        self.head = torch.nn.Linear(32,64,bias=False).requires_grad_(False)
        self.first = torch.randn(2,6,32)
        self.question = torch.randn(1,4,32).expand(2,-1,-1)
        self.prefix = torch.randn(1,1,32).expand(2,-1,-1)
        self.cue = torch.randn(1,3,32).expand(2,-1,-1)
        self.action = torch.randn(1,2,32).expand(2,-1,-1)

    def start(self,**kw):
        return self.bridge.segment(self.lang,self.bridge.initial(2),self.prefix,self.first,**kw)

    def ask(self,carry,**kw):
        return self.bridge.segment(self.lang,carry,self.prefix,self.question,self.cue,**kw)

    def test_answer_loss_reaches_first_writer(self):
        a = self.start()
        a.write_hidden.retain_grad()
        q = self.ask(a.submitted)
        self.head(q.answer_hidden)[:,1].mean().backward()
        self.assertGreater(float(a.write_hidden.grad.abs().sum()),0.)
        self.assertIsNone(self.head.weight.grad)
        self.assertEqual(self.calls,[1+4+6+4,1+4+4+4+3])
        self.assertEqual(a.submitted[0].numel()*a.submitted.element_size(),self.c.state_bytes)

    def test_write_cannot_read_the_training_answer(self):
        carry = self.start().submitted
        a = self.ask(carry)
        b = self.bridge.segment(self.lang,carry,self.prefix,self.question,-self.cue)
        torch.testing.assert_close(a.submitted,b.submitted,rtol=0,atol=0)
        self.assertFalse(torch.equal(a.answer_hidden,b.answer_hidden))

    def test_separate_cuts(self):
        carry = self.start().submitted
        disabled = self.start(write=False)
        self.assertTrue(torch.equal(disabled.submitted,self.bridge.initial(2)))
        no_read = self.ask(carry,read=False)
        zero = self.ask(self.bridge.initial(2))
        torch.testing.assert_close(no_read.answer_hidden,zero.answer_hidden)
        self.assertFalse(torch.equal(no_read.submitted,zero.submitted))
        with_read = self.ask(carry)
        self.assertFalse(torch.equal(with_read.answer_hidden,no_read.answer_hidden))
        swapped = self.ask(carry.flip(0))
        torch.testing.assert_close(swapped.answer_hidden,with_read.answer_hidden.flip(0))
        torch.testing.assert_close(swapped.submitted,with_read.submitted.flip(0))

    def test_action_order_can_only_reorder_action_scores(self):
        final = self.ask(self.start().submitted)
        a = self.bridge.decisions(final,self.head,self.action)
        b = self.bridge.decisions(final,self.head,self.action.flip(1))
        torch.testing.assert_close(a.logits,b.logits)
        torch.testing.assert_close(a.prediction,b.prediction.flip(1))
        torch.testing.assert_close(a.policy,b.policy.flip(1))

    def test_rejects_unreported_cache(self):
        def wrong(**kwargs):
            return SimpleNamespace(past_key_values=True)
        with self.assertRaises(RuntimeError):
            self.bridge.segment(wrong,self.bridge.initial(2),self.prefix,self.first)
