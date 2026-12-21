import tempfile
from pathlib import Path
import unittest

from nominations import EvidenceHead, Nominations, Proposal
from receipts import Receipts, Stale
from shadow import candidate_version, project


class CandidateAge(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path=Path(tmp.name)/"receipts.db"
        self.receipts=Receipts(self.path)
        self.addCleanup(lambda: self.receipts.close())
        self.heads={k:EvidenceHead(1,d) for k,d in
             (("high",("public",)),("low",("public",)),("secret",("private",)))}
        self.board=Nominations({"memory":"recall"})

    def fixture(self,g,*,version=1,blank=False,private_only=False):
        self.heads["low"]=EvidenceHead(version,("public",))
        proposals=[Proposal("secret",(("secret",1,"isolated"),),1.0)] if private_only else [
            Proposal("high",(("high",1,"" if blank else "Current evidence"),),.9),
            Proposal("low",(("low",version,"Past evidence"),),.2),
            Proposal("alias",(("low",version,"Restatement"),),.1),
            Proposal("secret",(("secret",1,"isolated"),),.1)]
        self.board.update("memory",g,proposals)

    @property
    def live(self):
        return {k:v.revision for k,v in self.heads.items()}

    def cycle(self,g,*,candidate=True,actual=True,settle=True,scope=("public",),realm="r"):
        dec=self.board.elect(g,self.heads,slots=1,byte_cap=1024,
             debt=self.receipts.debt(realm),
             candidate_debt=self.receipts.candidate_debt(realm) if candidate else None).decision
        self.receipts.put(realm,g,dec)
        view=project(dec,scope,self.live)
        if actual:
            self.receipts.acknowledge(realm,g,dec,"display",authorized=scope,
                                      live=self.live,observed=view)
            self.assertFalse(self.receipts.acknowledge(realm,g,dec,"display",authorized=scope,
                                      live=self.live,observed=view)[1])
        if settle:
            self.receipts.settle(realm,g,dec)
        return dec

    def key(self,root,version=1,scope=("public",)):
        return scope,candidate_version(scope,"recall",[(root,version)])

    def test_legacy_same_generation_keeps_pinned_election_digest(self):
        self.board.update("memory",1,[Proposal("only",(("x",1,"historical"),),.9)])
        heads={"x":EvidenceHead(1,("public",))}
        old=self.board.elect(1,heads,slots=1,byte_cap=1024)
        # Captured from unmodified 8a73f80 with the identical input.
        self.assertEqual(old.digest,
            "72e57a6aa8dac8a9b7e92158a4431a04eacef8a416f02acdc7ef68f870a8a79f")
        self.assertNotIn("candidate_eligible",old.decision)
        self.assertEqual(self.board.elect(1,heads,slots=1,byte_cap=1024),old)
        enabled=self.board.elect(2,heads,slots=1,byte_cap=1024,candidate_debt={})
        self.assertTrue(enabled.decision["candidate_eligible"])

    def test_matched_same_lane_candidate_promotes_fairly_after_cold_recovery(self):
        elected=[]
        for g in (1,2,3,4,5):
            self.fixture(g)
            d=self.cycle(g,settle=g!=3)
            elected.append(d["selected"][0]["roots"][0][0])
            if g==3:
                self.receipts.close()
                self.receipts=Receipts(self.path)
                self.assertEqual(self.receipts.candidate_debt("r")[self.key("low")],2)
                self.receipts.settle("r",g,d)
                self.receipts.settle("r",g,d)
                self.assertEqual(self.receipts.candidate_debt("r")[self.key("low")],3)
                self.assertEqual(self.receipts.debt("r")[("public",),"recall"],0)
        self.assertEqual(elected,["high","high","high","low","high"])

        self.board=Nominations({"memory":"recall"})
        control=[]
        for g in (1,2,3,4,5):
            self.fixture(g)
            d=self.cycle(g,candidate=False,realm="lane-only")
            control.append(d["selected"][0]["roots"][0][0])
        self.assertEqual(control,["high"]*5)

    def test_exact_revision_resets_old_debt_alias_blank_and_scope_do_not_age(self):
        self.fixture(1)
        first=self.cycle(1)
        self.assertEqual(len(first["candidate_eligible"]),3)  # alias is not a unit of debt
        self.assertEqual(self.receipts.candidate_debt("r")[self.key("low")],1)

        # No receipt and then a blank projection are not scoped opportunities.
        self.fixture(2)
        self.cycle(2,actual=False)
        self.fixture(3,blank=True)
        self.cycle(3)
        self.assertEqual(self.receipts.candidate_debt("r")[self.key("low")],1)
        self.fixture(4,private_only=True)
        self.cycle(4,scope=("private",))
        self.assertEqual(self.receipts.candidate_debt("r")[self.key("low")],1)
        self.assertEqual(self.receipts.candidate_debt("r")[self.key("secret",scope=("private",))],0)

        self.fixture(5,version=2)
        self.cycle(5)
        debt=self.receipts.candidate_debt("r")
        self.assertNotIn(self.key("low"),debt)
        self.assertEqual(debt[self.key("low",2)],1)
        self.assertNotIn(self.key("secret",scope=("public",)),debt)

    def test_mismatched_projection_does_not_manufacture_debt(self):
        self.fixture(1)
        d=self.cycle(1,actual=False,settle=False)
        with self.assertRaises(Stale):
            self.receipts.acknowledge("r",1,d,"display",authorized=("private",),
                                      live=self.live,observed=d["selected"])
        self.receipts.settle("r",1,d)
        self.assertEqual(self.receipts.candidate_debt("r"),{})
