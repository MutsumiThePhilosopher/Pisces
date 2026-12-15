"""Schema, provenance and missing-data tests for empirical implications."""
from dataclasses import asdict
from types import SimpleNamespace
import unittest

from . import activities as a
from .basis import History,Record
from .conjecture import digest
from .theory_graph import Anchor,CONCEPT,Graph
from .theory_probe import Probe,overlap,variables


class ConditionalProjection(unittest.TestCase):
    def setUp(self):
        event = Record("x","x",10,("self",),"receipt",speaker=a.REPORT)
        self.g = Graph(History().commit(event))
        self.source = {"E1":Anchor("x",10,digest(["intake",asdict(event)]))}
        self.statement = {k:"t" for k in CONCEPT}
        self.key = self.g.append("concept",dict(self.statement,refs=["E1"]),
                                  self.source,[],10,11,"metadata")
        self.rows = [(10,{"input.tool":"k","return.status":"confirmed"})]
        self.pattern = dict(when={"input.tool":"k"},field="return.status",
                            value="confirmed",meaning="m",limit="l")
        self.log = SimpleNamespace(authors={},results={})
        for i,status in enumerate(("unknown","confirmed","failed")):
            uid = str(i)
            self.log.authors[uid] = dict(uid=uid,seq=12+2*i,when=13+i,source=a.ACTOR,
                    value=dict(planned=uid,request=dict(tool="k",args={})))
            self.log.results[uid] = dict(uid="r"+uid,seq=13+2*i,source=a.REPORT,
                    value=dict(effect=uid,order=uid,tool="k",status=status))

    def test_unknown_and_wrong_order(self):
        p = Probe.accept(self.g,self.key,self.rows,14,self.pattern)
        result = list(p.evaluate(self.g,self.log))
        self.assertEqual([x.verdict for x in result],["unresolved","consistent","counterexample"])
        self.assertEqual([x.period for x in result],["later_replay","later_replay","subsequent"])
        with self.assertRaises(ValueError):
            variables(self.log.authors["0"],self.log.results["1"])

    def test_dependent_test_retired(self):
        p = Probe.accept(self.g,self.key,self.rows,14,self.pattern)
        self.g.append("concept",dict(self.statement,claim="u",refs=["E1"],replaces=self.key,
                      migration="m"),self.source,[self.key],15,16,"metadata")
        with self.assertRaises(ValueError):
            list(p.evaluate(self.g,self.log))

    def test_same_occurrence_conflict(self):
        p = Probe.accept(self.g,self.key,self.rows,14,self.pattern)
        q = Probe.accept(self.g,self.key,self.rows,14,dict(self.pattern,value="failed"))
        results = [*p.evaluate(self.g,self.log),*q.evaluate(self.g,self.log)]
        self.assertEqual([x["order"] for x in overlap(results)],[12,14,16])
        with self.assertRaises(ValueError):
            Probe.accept(self.g,self.key,self.rows,14,dict(self.pattern,when={"return.status":"failed"}))
