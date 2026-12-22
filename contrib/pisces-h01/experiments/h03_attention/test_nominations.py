import unittest

from nominations import EvidenceHead, Nominations, Proposal
from shadow import fingerprint, project


class Producers(unittest.TestCase):
    def setUp(self):
        self.n=Nominations(dict(vision="perception",episodic="recall",unfinished="continuation"))
        self.heads={r:EvidenceHead(1,("synthetic",)) for r in ("gauge","old","thought")}
        self.heads["remote"]=EvidenceHead(1,("private",))
        self.n.update("vision",1,(Proposal("measurement",(("gauge",1,{"reading":3}),),.8),))
        self.n.update("episodic",1,(Proposal("earlier",(("old",1,{"title":"last winter"}),),.6),))
        self.n.update("unfinished",1,(Proposal("remaining",(("thought",1,{"remaining":"compare"}),),.4),))

    def elect(self,generation,slots=3,heads=None):
        return self.n.elect(generation,self.heads if heads is None else heads,slots=slots,byte_cap=3000)

    def test_independent_update_keeps_losing_continuation(self):
        first=self.elect(1,slots=1)
        self.assertEqual([x["lane"] for x in first.decision["selected"]],["perception"])
        self.n.update("vision",2,())
        second=self.elect(2)
        self.assertEqual(dict(second.producer_versions),{"vision":2,"episodic":1,"unfinished":1})
        self.assertEqual({x["lane"] for x in second.decision["selected"]},{"recall","continuation"})
        pending=next(x for x in second.decision["selected"] if x["lane"]=="continuation")
        self.assertEqual(pending["cards"][0]["body"],{"remaining":"compare"})

    def test_authorized_second_consumer_never_re_elects(self):
        private=Proposal("record",(("remote",1,{"scope":"synthetic"}),),.9)
        self.n.update("episodic",2,(private,))
        e=self.elect(1)
        got=project(e.decision,["synthetic"],{k:x.revision for k,x in self.heads.items()})
        self.assertEqual({x["lane"] for x in got},{"perception","continuation"})
        self.assertEqual(self.elect(1).digest,e.digest)
        with self.assertRaises(ValueError):
            self.elect(1,slots=2)

    def test_revised_unknown_and_stale_producer_cannot_nominate(self):
        self.n.update("vision",2,(Proposal("ghost",(("undefined",1,{"reading":3}),),100.),))
        with self.assertRaises(ValueError):
            self.n.update("vision",1,())
        e=self.elect(1,heads=dict(self.heads,old=EvidenceHead(2,("synthetic",))))
        self.assertEqual([x["lane"] for x in e.decision["selected"]],["continuation"])

    def test_source_input_mutation_does_not_mutate_nominations(self):
        detail={"pending":["check A"]}
        self.n.update("unfinished",2,(Proposal("bounded",(("thought",1,detail),),.7),))
        detail["pending"].append("tamper")
        decision=self.elect(1).decision
        selected=next(x for x in decision["selected"] if x["id"]==fingerprint(["unfinished","bounded"]))
        self.assertEqual(selected["cards"][0]["body"],{"pending":["check A"]})
