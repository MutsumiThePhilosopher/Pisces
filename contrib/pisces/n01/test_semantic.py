import importlib.util
import unittest
from types import SimpleNamespace

enabled = all(importlib.util.find_spec(n) for n in ("numpy","torch","safetensors"))

if enabled:
    import torch
    from .semantic import Features,Survey,batches,fingerprint,read_file
    from .visible import score_versions


@unittest.skipUnless(enabled,"torch + numpy + safetensors required")
class SurveyTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(747)
        self.survey = Survey(16,.02)
        calls = []
        def tokens(lines):
            return torch.tensor([[ord(k)%127 for k in s] for s in lines])
        def language(inputs_embeds,past_key_values,use_cache,output_hidden_states,return_dict):
            self.assertFalse(use_cache)
            self.assertIsNone(past_key_values)
            calls.append(inputs_embeds.clone())
            x = inputs_embeds.cumsum(1)
            return SimpleNamespace(hidden_states=(inputs_embeds,x,x+x.tanh()),last_hidden_state=x+x.tanh(),
                                   past_key_values=None)
        embedding = torch.nn.Embedding(128,16).requires_grad_(False)
        self.pipe = SimpleNamespace(prefix="abc",tokens=tokens,embeddings=lambda s:embedding(tokens(s)),language=language)
        self.calls = calls

    def test_differentiable_frozen_encoder(self):
        x = self.survey(self.pipe,["today","other"])
        self.assertEqual(tuple(x.shape),(2,4,16))
        x[0,-1,0].backward()
        for t in (self.survey.initial,self.survey.write):
            self.assertGreater(float(t.grad.norm()),0)
        self.assertEqual(self.calls[0].shape[1],3+4+5+4)

    def test_no_question_or_sibling_row_influence(self):
        lines = ("a","aa","bbb","BA","z","kk")
        vectors = batches(self.pipe,self.survey,lines,4)
        split = batches(self.pipe,self.survey,lines[::-1],1)
        torch.testing.assert_close(vectors,split.flip(0))
        db = Features(vectors,lines,"dummy")
        torch.testing.assert_close(db.vectors(["bbb","a"]),vectors[[2,0]])
        self.assertNotEqual(fingerprint(lines),fingerprint(lines[::-1]))
        with self.assertRaises(ValueError):
            read_file("not-needed","test")

    def test_explicit_summary_evaluation(self):
        a = [dict(next_ids=[5,5,9,9],restricted=[0,0,1,1])]
        b = [dict(next_ids=[5,9,5,9],restricted=[0,1,0,1])]
        self.assertEqual(score_versions(a,b,[5,9])["changed"]["raw"],2)
        self.assertEqual(score_versions(a,a,[5,9])["changed"]["raw"],0)
        self.assertEqual(score_versions(a,a,[5,9])["confirmed"]["forced"],2)
