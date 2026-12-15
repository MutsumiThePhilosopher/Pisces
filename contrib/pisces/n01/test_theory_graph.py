"""Protocol properties only. These traces are not training or evaluation data."""
from dataclasses import asdict,replace
import unittest

from .basis import History,Record
from .conjecture import digest
from .theory_graph import Anchor,BRIDGE,CONCEPT,Graph


def source(uid,seq):
    src = Record(uid,uid,seq,("self",),"receipt",speaker="meter")
    return src,Anchor(uid,seq,digest(["intake",asdict(src)]))


class GraphProperties(unittest.TestCase):
    def setUp(self):
        f,g = source("f",10)
        x,y = source("x",12)
        self.g = Graph(History().commit(f).commit(x))
        self.visible = {"E1":g,"E2":y}

    def append(self,title,*prior,**changes):
        p = {k:title for k in CONCEPT}
        p.update(refs=["E1"])
        p.update(changes)
        return self.g.append("concept",p,self.visible,prior,12,13,"origin")

    def test_versions_and_independent_history(self):
        left = self.append("a")
        right = self.append("b",refs=["E2"])
        p = {k:"z" for k in BRIDGE}
        p.update(left=left,right=right,refs=["E1"])
        bridge = self.g.append("bridge",p,self.visible,[left,right],12,13,"origin")
        dep = self.append("c",bridge,needs=[bridge])
        self.assertEqual(set(self.g.connected(left)),{left,right,bridge,dep})
        self.assertEqual(self.g.roots(dep),{"f","x"})
        h = self.g.head
        with self.assertRaises(ValueError):
            self.append("d",left,dep,needs=[dep],replaces=left,migration="m")
        self.assertEqual(self.g.head,h)
        self.assertTrue(self.g.active(dep))
        new = self.append("d",left,refs=["E2"],against=["E1"],replaces=left,migration="m")
        self.assertEqual(self.g.entries[new].family,left)
        self.assertEqual(self.g.entries[new].version,2)
        self.assertTrue(self.g.active(right))
        self.assertFalse(self.g.active(left))
        self.assertFalse(self.g.active(dep))
        self.assertFalse(self.g.active(bridge))
        self.assertEqual(self.g.connected(right),(right,))
        self.assertEqual(self.g.view([left])[left]["content"]["term"],"a")
        self.assertTrue(self.g.history.available("f",20))
        self.assertEqual(self.g.history.read(self.g.entries[new].uid).reasons,())

    def test_unbound_support_is_not_assigned(self):
        first = self.g.head
        for bad in (dict(refs=[]),dict(refs=["E3"]),dict(needs=["T1"]),
                    dict(against=["E1"]),dict(replaces="T1",migration="m")):
            with self.assertRaises(ValueError):
                self.append("a",**bad)
        actual = self.visible["E1"]
        for corrupted in (replace(actual,seq=14),replace(actual,payload="x")):
            self.visible["E1"] = corrupted
            with self.assertRaises(ValueError):
                self.append("a")
        self.assertEqual(self.g.head,first)
        self.assertEqual(self.g.history.version,2)

    def test_daily_versions_are_real_derivations_in_the_owning_history(self):
        from . import activities as a
        from .theory_graph import Notebook
        from .conjecture import canonical
        h = self.g.history
        for turn,ref in enumerate(("f","x"),1):
            graph = Notebook(h)
            snap = dict(history=h.version,when=14+turn,refs={"e1":ref})
            graph.offer(snap)
            value = dict(term="notification",definition="visible indicator",
                         scope="the displayed area",claim="possibly unread",
                         alternative="application badge",prediction="may change when opened",
                         question="what changed since the last picture?")
            if turn==2:
                self.assertIn("T1",snap["theories"])
                value.update(replaces="T1",migration="later view",claim="also present when open")
            request = a.parse(canonical(dict(refs=["e1"],concept=value)))
            author = "reflection:"+str(turn)
            records = graph.draft(h,request,snap,author,15+turn)
            self.assertEqual(len(graph.entries),turn-1)
            h = h.commit(Record(author,author,15+turn,("self",),"derived",
                         canonical(dict(request=request)),based_on=(ref,),speaker=a.INNER))
            for r in records:
                h = h.commit(r)
        graph = Notebook(h)
        self.assertFalse(graph.active("T1"))
        self.assertTrue(graph.active("T2"))
        self.assertTrue(h.available("f",19))
        self.assertEqual(graph.entries["T2"].family,"T1")
        self.assertEqual(graph.roots("T2"),{"x"})
