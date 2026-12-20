"""The synthetic migration comparison has independent, non-renewable bounds."""
import gzip
from pathlib import Path
import tempfile
import unittest

from native import BASE
from experiments import window_study as study
from pisces_h01.codec import Rejected,hashed


class Caps(unittest.TestCase):
    def test_study_order_and_cumulative_holds(self):
        self.assertEqual(BASE,study.HERE)
        plan=list(study.order())
        self.assertEqual(len(plan),len(set(plan)))
        self.assertEqual((len(plan),study.TERRA,study.FLASH,study.WALL),(24,6000000,10000000,3600))
        self.assertEqual([x[1] for x in plan[:4]],["baseline","baseline","tied","tied"])
        for lane,cap in (("codex",6000000),("deepseek",10000000)):
            self.assertEqual(len([p for p in plan if p[0]==lane]),12)
            hold=study.reserve(lane,0)
            self.assertEqual(hold,study.reserve(lane,cap-hold))
            with self.assertRaises(Rejected):
                study.reserve(lane,cap-hold+1)
            with self.assertRaises(Rejected):
                study.reserve(lane,-1)
        with self.assertRaises(Rejected):
            study.reserve("alias",0)

    def test_uncertain_usage_rejected_and_receipt_never_replaced(self):
        for lane,model in (("deepseek","deepseek-flash"),("codex","gpt-6.1-terra")):
            hold=study.reserve(lane,0)
            use=dict(in_tok=1000,out_tok=21,think_tok=17,cached=500,uncached=500)
            record=dict(status="terminal",retries=0,model=model,usage=use)
            amount=study.charge(lane,record,hold)
            self.assertTrue(0<amount<=hold)
            if lane=="codex":
                self.assertEqual(amount,1021)
            else:
                with self.assertRaises(Rejected):
                    study.charge(lane,dict(record,usage=dict(in_tok=1000,out_tok=21)),hold)
            for change in (dict(status="unknown"),dict(retries=1),dict(model="other"),
                           dict(usage=dict(use,out_tok=4097)),dict(usage=dict(use,uncached=0)),
                           dict(usage=dict(use,think_tok=22)),dict(usage=None)):
                with self.assertRaises(Rejected):
                    study.charge(lane,dict(record,**change),hold)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            study.store(folder,"authority",{"calls":24})
            with self.assertRaises(FileExistsError):
                study.store(folder,"authority",{"calls":48})
            self.assertEqual((folder/"authority").read_text().strip(),'{"calls":24}')

    def test_tamper_and_partial_sets_do_not_start(self):
        raw=gzip.compress(b"{}")
        for digest in ("0"*64,__import__("hashlib").sha256(raw).hexdigest()):
            with self.assertRaises(Rejected):
                study.run(raw,digest,paid=False)

    def test_score_unexecuted_output_and_do_not_retain_private_fields(self):
        labels=["abcdefghijklmnop","qrstuvwxyzabcdef","ghijklmnopqrstuv"]
        body="```bash\nFINAL='"+" ".join(labels)+"'\n```"
        result=dict(response=body)
        self.assertEqual(study.summarize(result,dict(labels=labels)),body)
        self.assertEqual(result["explicit_hash"],hashed(body))
        self.assertTrue(result["ordered"] and result["literal_final"])
        self.assertNotIn("response",result)
        noisy=dict(response=body+"\necho arbitrary")
        study.summarize(noisy,dict(labels=labels))
        self.assertFalse(noisy["literal_final"])
