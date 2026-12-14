"""The cheap reference model and a differentiable CPU stand-in exercise data flow."""
import importlib.util
from random import Random
from types import SimpleNamespace
import unittest


enabled = all(importlib.util.find_spec(x) for x in ("torch","safetensors","numpy"))
if enabled:
    import torch
    from .encounters import pool
    from .native import Interface,NativeSpec
    from .native_fit import Prior,compute
    from .semantic import Features
    from .slate import Resolver,Spec


@unittest.skipUnless(enabled,"requires torch + safetensors + numpy")
class Native(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(82371)
        self.c = Spec(width=16,rank=16,hidden=16,sketch=8,depth=1)
        self.model = Resolver(self.c).eval().requires_grad_(False)
        self.reader = Interface(NativeSpec(16,16,.1))
        vocab = torch.nn.Embedding(128,16).requires_grad_(False)
        def tokens(lines):
            return torch.tensor([[ord(k)%128 for k in s] for s in lines])
        def language(inputs_embeds,past_key_values,use_cache,return_dict):
            self.assertFalse(use_cache)
            self.assertIsNone(past_key_values)
            return SimpleNamespace(last_hidden_state=inputs_embeds.cumsum(1),past_key_values=None)
        self.pipe = SimpleNamespace(prefix="p",suffix="answer:",tokens=tokens,embeddings=lambda texts:vocab(tokens(texts)),
                                    head=torch.nn.Linear(16,24).requires_grad_(False),language=language)
        self.state = torch.randn(3,self.c.hidden)
        self.questions = ["什么时候？"]*3

    def test_native_loss_and_independent_controls(self):
        context = self.state.clone().requires_grad_(True)
        score = self.reader(self.model,self.pipe,context,self.questions)
        self.assertFalse(torch.equal(score.logits[0],score.logits[1]))
        blind = self.reader(self.model,self.pipe,context,self.questions,read=False)
        torch.testing.assert_close(blind.logits[0],blind.logits[1])
        norev = self.reader(self.model,self.pipe,context,self.questions,revise=False)
        torch.testing.assert_close(norev.revised,context)
        torch.testing.assert_close(norev.logits,score.logits)
        self.assertFalse(torch.equal(norev.policy,score.policy))
        loss,counts = compute(score,torch.tensor([1,3,7]),torch.arange(8))
        loss.backward()
        for x in (self.reader.up[1].weight,self.reader.down[1].weight,self.reader.writers,context):
            self.assertTrue(torch.isfinite(x.grad).all() and float(x.grad.norm())>0)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        self.assertEqual(len(counts),4)

    def test_working_write_precedes_output(self):
        a = self.reader(self.model,self.pipe,self.state,self.questions)
        self.pipe.suffix = "different:"
        b = self.reader(self.model,self.pipe,self.state,self.questions)
        torch.testing.assert_close(a.write_vectors,b.write_vectors)
        torch.testing.assert_close(a.prediction,b.prediction)
        self.assertFalse(torch.equal(a.logits,b.logits))

    def test_untruncated_loss_reaches_the_earlier_probes(self):
        from .native_grad import trace,measure
        from .semantic import Survey
        def recompute(inputs_embeds,past_key_values,use_cache,return_dict,output_hidden_states=False):
            self.assertFalse(use_cache)
            self.assertIsNone(past_key_values)
            middle = inputs_embeds.cumsum(1)
            final = middle.tanh().cumsum(1)
            return SimpleNamespace(last_hidden_state=final,past_key_values=None,
                                   hidden_states=(inputs_embeds,middle,final) if output_hidden_states else None)
        self.pipe.language = recompute
        self.model.memory.project.calibrate(torch.randn(32,4,16),torch.randn(30,4,16))
        self.reader.requires_grad_(False)
        survey = Survey(16,.1)
        samples = [("小镇周三",40),("取件提醒",12),("小镇周五",44)]
        path = trace(self.model,self.reader,survey,self.pipe,samples,"小镇原定哪天？")
        result = measure(path,survey,torch.tensor([1]))
        self.assertFalse(result["severed_language_has_gradient_path"])
        self.assertEqual(len(result["per_event_rms"]),len(samples))
        self.assertTrue(all(min(row[2:])>0 for row in result["per_event_rms"]))
        self.assertTrue(all(p.grad is None for m in (self.reader,self.model) for p in m.parameters()))

    def test_resource_probe_contrasts_training_depths(self):
        from .capacity import Meter,loop
        from .semantic import Survey
        embed = torch.nn.Embedding(128,16).requires_grad_(False)
        def lang(inputs_embeds,past_key_values,use_cache,return_dict,output_hidden_states=False):
            self.assertFalse(use_cache)
            self.assertIsNone(past_key_values)
            middle = inputs_embeds.cumsum(1)
            final = middle.tanh().cumsum(1)
            return SimpleNamespace(last_hidden_state=final,past_key_values=None,
                                   hidden_states=(inputs_embeds,middle,final))
        self.pipe.embeddings = lambda lines: embed(self.pipe.tokens(lines))
        self.pipe.language = torch.nn.Identity()
        self.pipe.language.forward = lang
        survey = Survey(16,.1)
        self.model.memory.project.calibrate(torch.randn(32,4,16),torch.randn(30,4,16))
        weights = list(self.reader.parameters())+list(survey.parameters())
        opt = torch.optim.AdamW(weights,lr=.0001)
        for depth in range(3):
            with Meter("cpu") as monitor:
                report = monitor.measure("depth",lambda:loop(self.pipe,(self.model,self.reader,survey),
                                                             3,2,2,depth,opt if depth else None))
            self.assertIsNone(report["mean_w"])
            self.assertEqual(report["updated"],depth>0)
            self.assertEqual("earlier_write" in report["norms"],depth==2)
            self.assertEqual("feedback" in report["norms"],depth>0)

    def test_reference_sampler_varies_only_history(self):
        notices,queries = pool("fit")
        bank = Features(torch.randn(len(notices)+len(queries),4,16),notices+queries,"stand-in")
        self.model.memory.project.calibrate(bank.rows[:len(notices)],bank.rows[len(notices):])
        source = Prior(self.model,bank,False,3939,512)
        data,q,forms,labels = source.get(Random(67),8,4)
        self.assertEqual(len(set(forms)),1)
        self.assertEqual(sorted(labels.tolist()),list(range(8)))
        self.assertTrue(torch.equal(q,q[:1].expand_as(q)))
        self.assertFalse(torch.equal(data[:1].expand_as(data),data))
