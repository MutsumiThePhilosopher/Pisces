"""Boundary checks for the single chronological read, not capability data."""
from dataclasses import replace
from types import SimpleNamespace as Obj
import unittest

import torch

from . import (activities as a,basis,deliberation,episodes,experience_follow as f,
               experience_outlook as old,reappraisal,semantic_read,theory_graph)
from .conjecture import canonical


class DailyHistory(unittest.TestCase):
    def test_displayed_proposal_shape_is_the_one_the_owner_parses(self):
        from . import operations
        sample, = [s for s in a.PROTOCOL.splitlines() if s.startswith("{")]
        value = a.parse(sample)
        self.assertIsInstance(value["activity"],str)
        self.assertIsInstance(value["tool"],str)
        self.assertIsInstance(value["args"],dict)
        self.assertIsInstance(value["refs"],list)
        for tool in operations.LOCAL|operations.REMOTE|operations.GRAPHICAL:
            self.assertIn(canonical(tool),a.signature(tool))
        with self.assertRaises(ValueError):
            a.parse(canonical({"tool":{"name":"measure","args":{}}}))
        with self.assertRaises(ValueError):
            operations.validate("measure",{"text":"an unbound field"})

    def test_handoff_cost_belongs_to_the_requested_activity(self):
        ledger = []
        rows = {}
        def add(uid,source,**values):
            ledger.append(Obj(uid=uid,speaker=source))
            rows[uid] = values
        log = Obj(history=Obj(events=ledger),read=rows.__getitem__)
        effort = episodes.Effort()
        add("t",a.LANGUAGE,kind="started",activity="reading")
        add("math",a.LANGUAGE,kind="inference",op="plan",turn="t",asked=1,delivered=2000001)
        add("p",a.ACTOR,activity="reading")
        add("e",a.LANGUAGE,kind="end",turn="t",status="proposal")
        self.assertEqual(effort.reading(log,"reading")["主动操作回执"],0)
        add("other",a.LANGUAGE,kind="started",activity="different")
        add("cancel",a.LANGUAGE,kind="end",turn="other",status="rejected")
        add("r",a.REPORT,order="p",tool="look",status="confirmed",picture="v",
            actual_start=3000000,actual_end=3100000)
        cost = effort.reading(log,"reading")
        self.assertEqual(cost,effort.reading(log,"reading"))
        self.assertEqual((cost["推理累计秒"],cost["操作累计秒"],cost["实测确认"]),(2.,.1,1))
        other = effort.reading(log,"different")
        self.assertEqual((other["其中协议退回"],other["带图确认"]),(1,0))
        self.assertIsNone(other["操作累计秒"])

    def test_only_matched_device_evidence_can_close_a_prediction(self):
        reader = semantic_read.Reader.__new__(semantic_read.Reader)
        reader.original = reader.initial = None
        reader.reset()
        reader.seal = "v"
        def observe(uid,**changes):
            reader.registrations["f"] = dict(tool="look",release="v",when="t",
                                              parameters="bound",issued=1)
            reader.actors["order"] = (2,"t","bound")
            event = dict(semantic_prediction="f",order="order",status="confirmed",tool="look",
                         actual_start=3,actual_end=4,picture="r",result=dict(current_at_capture=True))
            event.update(changes)
            reader.confirmed(uid,event,6)
        observe("stale",result=dict(current_at_capture=False))
        observe("missing",actual_start=None)
        observe("uncertain",status="unknown")
        observe("different",tool="mouse")
        observe("valid")
        self.assertEqual(list(reader.pending),["valid"])
        self.assertEqual(reader.elapsed["valid"],(.000004,.000001))

    def test_matched_measurement_can_recall_a_claim_but_not_restore_it(self):
        h = basis.History()
        for uid,at in [("before",1),("after",2)]:
            h=h.commit(basis.Record(uid,uid,at,("self",),"receipt",speaker="meter"))
        row = canonical(dict(author="a",field="idea",text="a tentative explanation"))
        h=h.commit(basis.Record("i","i",3,("self",),"derived",content=row,speaker=reappraisal.VERSION,
                                based_on=("after",)))
        notebook = theory_graph.Notebook(h)
        def snap():
            x = dict(when=8,history=h.version,refs={},meaning=dict(consequences=dict(matches=[
                dict(before="before",after="after",available=3,tool=None,cost=None,movement=.2)])))
            notebook.consequences(None,x)
            return x
        x = snap()
        self.assertEqual(x["refs"]["w1"],"after")
        self.assertIn("I3",x["theories"])
        self.assertEqual(x["source_links"]["I3"]["原依据"],["w1"])
        h=h.commit(basis.Record("revision","revision",4,("self",),"receipt",content="withdrawn",speaker="self",
                                cuts=(basis.Cut("i"),)))
        notebook.sync(h)
        x = snap()
        self.assertNotIn("I3",x.get("theories",{}))
        self.assertNotIn("I3",x["source_links"])
        self.assertEqual(x["refs"]["w1"],"after")

    def test_earlier_read_cannot_see_todays_future_or_price_passive_time(self):
        net = f.Transition(12)
        x = torch.zeros(4,sum(net.groups))
        x[:,36] = torch.tensor([0,1,0,1])
        values = torch.randn(4,2560)
        store = old.Memory(x,torch.tensor([1,3,5,7]),values,["a","b","c","d"])
        links = [f.Link("a","b","look",2,3,(.5,.1)),f.Link("b","c",None,4,5,None),
                 f.Link("c","d","look",6,7,(1.,.8))]
        bank = f.Bank.gather(store,links,x[1:])
        def read(b):
            feat = net.features(x[1:3],values[:2],torch.tensor([6,6]),b)
            return net(feat,values[:2],b)
        first = read(bank)
        other = bank.after.clone()
        other[-1].fill_(1000.)
        second = read(replace(bank,after=other))
        self.assertTrue(torch.equal(first.value,second.value))
        self.assertEqual(first.attention[:,-1].sum().item(),0.)
        self.assertTrue(first.timed[0].any())
        self.assertFalse(first.timed[1].any())
        torch.testing.assert_close(first.time[0],torch.tensor([.5,.1]))

    def test_native_suffix_retains_exact_image_slots(self):
        emb = torch.nn.Embedding(20,5)
        model = Obj(get_input_embeddings=lambda:emb)
        ids = torch.tensor([[1,2,3]])
        src = dict(input_ids=ids,inputs_embeds=emb(ids),mm_token_type_ids=torch.tensor([[0,1,0]]),
                   attention_mask=torch.ones_like(ids),image_grid_thw=torch.tensor([[1,2,2]]))
        end = deliberation.continue_feed(model,src,torch.tensor([[4,5]]))
        self.assertEqual(end["mm_token_type_ids"].tolist(),[[0,1,0,0,0]])
        self.assertEqual(end["input_ids"].tolist(),[[1,2,3,4,5]])
        self.assertTrue(torch.equal(src["inputs_embeds"],end["inputs_embeds"][:,:3]))
        self.assertEqual(src["input_ids"].shape,(1,3))
        info = dict(generated=40,budget=100,closed=False,input=3,seconds=.1)
        self.assertFalse(deliberation.check(info,100))
        self.assertTrue(deliberation.check(dict(info,closed=True),100))
        self.assertTrue(deliberation.check(dict(info,generated=100),100))
