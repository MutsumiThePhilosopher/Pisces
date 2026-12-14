"""No model checkpoint, network access or application accounts needed."""
import importlib.util
from types import SimpleNamespace
import unittest

ready = all(importlib.util.find_spec(k) for k in ("numpy","torch","safetensors"))
if ready:
    import torch
    from .crossed_grade import Calendar,analyze,explicit
    from .crossed_pack import prepare
    from .crossed_diagnose import materials,tally
    from .crossed_practice import renaming
    from .crossed_scene import dialect,episodes
    from .crossed_turn import Encoder,read
    from .rival_fit import objective
    from .rival_turn import store
    from .test_relay import Surface
    from .weave import Model,material
    from .weave_fit import prepare as training


if ready:
    class Tiny(Surface):
        def __init__(self):
            super().__init__()
            self.mem = self.decoder.memory
            self.tokenizer = self

        def encode_batch(self,sentences,add_special_tokens=False):
            return [SimpleNamespace(ids=list(s.encode())) for s in sentences]

        def lex(self,ids,kinds):
            valid = ids>=0
            z = ((ids.float()[:,:,None]+1.)*(torch.arange(64)+1.)*.005).sin()
            return z*valid[:,:,None],valid,None


@unittest.skipUnless(ready,"requires tensor extras")
class Crossed(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(754)
        torch.set_num_threads(1)
        self.stream = Tiny()
        self.net = Model(self.stream.decoder.c)

    def test_only_two_speakers_can_move(self):
        import json
        for mode in ("dev","dates","places"):
            rows,back,packet,seal = prepare(mode,246731,40)
            obs = json.loads(packet["messages"])
            questions = json.loads(packet["questions"])
            for j in range(0,len(rows),2):
                a,b = rows[j:j+2]
                self.assertEqual(a.questions,b.questions)
                self.assertEqual(a.changed,b.changed)
                self.assertListEqual(questions[back[j]],list(a.questions))
                self.assertListEqual(obs[back[j]],[list(x) for x in a.observations])
                self.assertEqual(len(a.changed),2)
                self.assertEqual(set(a.sources),set(range(8)))
                self.assertEqual(sorted(a.labels),sorted(b.labels))
                self.assertEqual({k for k in range(8) if a.labels[k]!=b.labels[k]},set(a.changed))
                self.assertEqual({k for k in range(8) if a.sources[k]!=b.sources[k]},set(a.changed))
                self.assertEqual(sum(x!=y for x,y in zip(a.observations,b.observations)),2)
            self.assertEqual(seal["count"],40)

    def test_no_batch_cache_or_neighbor_can_select_the_source(self):
        self.net.eval()
        items = ["山里的花","两件完全不同的事情","花","🍃"]
        together = self.net.imprint(self.stream,items)
        separately = torch.cat([self.net.imprint(self.stream,[item]) for item in items])
        torch.testing.assert_close(together,separately)
        self.assertTrue(torch.isfinite(together).all())
        self.assertEqual(together.shape,(len(items),self.net.c.row-2))
        old = self.stream.vector(items)
        torch.testing.assert_close(together[:,-self.net.c.rank:],old[:,-self.net.c.rank:])
        with self.assertRaises(ValueError):
            material(self.stream,[""])
        with self.assertRaises(ValueError):
            material(self.stream,["a"*257])

    def test_independent_observation_and_packed_training_agree(self):
        self.net.eval().requires_grad_(False)
        sample = list(episodes(dialect("dev"),1457,4))
        pack = training(self.stream,sample)
        rows = [example for pair in sample for example in pair]
        encoder = Encoder(self.stream,self.net,False)
        state = store(encoder,[[list(item) for item in r.observations] for r in rows])
        questions = [list(r.questions) for r in rows]
        outputs = read(encoder,self.stream.decoder,self.net.read,state,questions,controls=True)
        reference = pack.read(torch.arange(len(rows)),self.stream.decoder,self.net)
        torch.testing.assert_close(outputs["actual.forecast"],reference.forecast.sigmoid())
        torch.testing.assert_close(outputs["actual.source"],reference.scores.argmax(-1))
        self.assertTrue((outputs["last.source"]==7).all())

    def test_later_loss_can_shape_retention_without_changing_heads(self):
        self.net.train()
        bank = training(self.stream,episodes(dialect("fit"),1842,4))
        out = bank.read(torch.arange(8),self.stream.decoder,self.net)
        objective(out,bank.target).backward()
        for layer in (self.net.write.attend,self.net.write.local,self.net.read.map):
            self.assertTrue(torch.isfinite(layer.weight.grad).all())
            self.assertGreater(layer.weight.grad.abs().sum().item(),0.)
        self.assertTrue(all(p.grad is None for p in self.stream.decoder.parameters()))

    def test_replay_grades_actual_days_only_and_scores_wrong_sources_as_wrong(self):
        rows,_,_,_ = prepare("dev",43185,5)
        positions = torch.tensor([r.sources for r in rows])
        target = torch.tensor([r.labels for r in rows])
        item = dict(source=positions,word=target,action=target,forecast=(target[:,:,None]==torch.arange(7)))
        incorrect = dict(item,source=positions[torch.arange(len(rows))^1])
        results,_ = analyze(rows,dict(one=item,opposite=incorrect),True)
        self.assertEqual(results["one"]["source"],5)
        self.assertEqual(results["one"]["exchanged"],0)
        self.assertEqual(results["one"]["receipts"]["right"],80)
        self.assertEqual(results["opposite"]["source"],0)
        self.assertEqual(results["opposite"]["joint"],5)
        places,_ = analyze(rows,dict(one=item),False)
        self.assertNotIn("receipts",places["one"])
        self.assertNotIn("joint",places["one"])
        self.assertLess(explicit(rows)[1]["max_bytes"],16448)

    def test_calendar_defer_is_not_an_open(self):
        book = Calendar(torch.tensor([[7,1,4]]))
        try:
            r = book.act(torch.tensor([[7,7,2]]))
            self.assertEqual((r["opened"],r["deferred"],r["missed"],r["right"]),(1,2,1,1))
            with self.assertRaises(ValueError):
                book.act(torch.tensor([[7,-1,4]]))
        finally:
            book.db.close()

    def test_renaming_holds_chronology_positions_and_days_fixed(self):
        ordinary = list(episodes(dialect("fit"),4112,50))
        changed = list(renaming(ordinary,39))
        self.assertEqual(changed,list(renaming(ordinary,39)))
        for before,after in zip(ordinary,changed,strict=True):
            for left,right in zip(before,after,strict=True):
                self.assertEqual(left.sources,right.sources)
                self.assertEqual(left.labels,right.labels)
                self.assertEqual(left.changed,right.changed)
                self.assertEqual(sum(a!=b for a,b in zip(left.questions,right.questions)),4)
                self.assertEqual(sum(a!=b for a,b in zip(left.observations,right.observations)),4)
                self.assertEqual([v for _,v in left.observations],[v for _,v in right.observations])

    def test_diagnostic_matching_changes_one_factor(self):
        groups = materials(25,24825)
        labels = [v for pair in groups["trace"] for v in pair]
        chosen = torch.tensor([r.sources for r in labels])
        self.assertEqual(tally(chosen,labels)["pairs"],25)
        swap = tally(chosen[torch.arange(len(labels))^1],labels)
        self.assertEqual(swap["pairs"],0)
        self.assertEqual(swap["other_person_same_topic"],100)
        for (a,_),(b,_) in zip(groups["development"],groups["places-questions"],strict=True):
            self.assertEqual(a.observations,b.observations)
            self.assertNotEqual(a.questions,b.questions)
