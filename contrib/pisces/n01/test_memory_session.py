"""The semantic overlay must be causal, reversible and separate from facts."""
from dataclasses import asdict
from types import SimpleNamespace
import unittest

import torch

from .basis import History,Record
from .conjecture import digest
from .episode_pairs import Binding
from .memory_session import Candidate,Stream,TheoryWrite
from .source_link import Referenced
from .grounded_link import TemporalLayout
from .theory_graph import Anchor,CONCEPT,Graph


class Batch(SimpleNamespace):
    def __len__(self):
        return len(self.bindings)


class StreamProperties(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        torch.set_num_threads(1)
        layout = TemporalLayout(16,4,5,3,width=12,heads=3,recent=1,physical_size=5)
        self.link = Referenced(layout)
        self.data = Batch(
            bindings=[Binding("x"+str(i),i,i,"v"+str(i),"s",i,"p","a",(),i+100,0)
                      for i in range(1,6)],
            world=dict(field=torch.randn(5,7,4),slots=torch.randn(5,3,5),
                       belief=torch.randn(5,3),change=torch.randn(5,13)),
            content=torch.randn(5,5,16))
        self.stream = Stream.replay(self.link,"v",self.data,5)

    def test_prefix_binding(self):
        stream = self.stream
        self.assertFalse(any(b.later for b in stream.keys))
        earlier = Stream.replay(self.link,"v",self.data,3)
        self.assertEqual(earlier.read("x3").check().seal,stream.read("x3").check().seal)
        batch = self.link.project(**self.data.world,content=self.data.content)
        for i in (0,2,4):
            view = stream.read(stream.keys[i].uid)
            torch.testing.assert_close(view.numeric,batch.bank(torch.tensor([i]),1))
            torch.testing.assert_close(view.forecast[0],batch.forecast[i])
        changed = stream.read("x4")
        changed.numeric.zero_()
        with self.assertRaises(ValueError):
            changed.check()
        stream.read("x4").check()

    def test_theory_revision_recomputes_only_derived_state(self):
        view = self.stream.read("x5")
        head = self.stream.head
        record = Record("e","e",1,("self",),"receipt",speaker="source")
        graph = Graph(History().commit(record))
        seen = {"E1":Anchor("e",1,digest(["intake",asdict(record)]))}
        statement = {k:"a" for k in CONCEPT}
        report = {"input":{"context":"p","revision":"m"},
                  "answer":{"answer":"x","truncated":False}}
        key = graph.append("concept",dict(statement,refs=["E1"]),seen,[],1,2,digest(report))
        candidate = Candidate.freeze("p",digest("x"),"m",view.seal,self.data.content[:1])
        with self.assertRaises(ValueError):
            TheoryWrite.accept(graph.entries[key],report,candidate,self.stream.read("x4"))
        binding = TheoryWrite.accept(graph.entries[key],report,candidate,view)
        node = self.stream.theory("x5",graph,{key:binding}).check()
        self.assertEqual(node.physical,view.physical)
        self.assertNotEqual(view.seal,node.seal)
        self.assertFalse(torch.equal(node.forecast,view.forecast))
        graph.append("concept",dict(statement,refs=["E1"],claim="b",replaces=key,migration="m"),
                     seen,[key],1,3,"revision")
        self.assertEqual(self.stream.theory("x5",graph,{key:binding}).seal,view.seal)
        self.assertEqual(self.stream.head,head)
