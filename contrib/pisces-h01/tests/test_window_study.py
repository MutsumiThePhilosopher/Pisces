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

    def test_context_errors_keep_the_hold_and_exclude_service_text(self):
        from pisces_h01.codex_rpc import category
        from experiments.window_transport import rejection
        from types import SimpleNamespace
        self.assertEqual(category({"code":"context_length_exceeded"}),"context_limit")
        self.assertEqual(category({"code":"contextWindowExceeded"}),"context_limit")
        for reason in ("context_limit","opaque provider detail"):
            r=SimpleNamespace(remote_end=False,harness_end=True,reason=reason,usage=None)
            result=rejection(r,True)
            diagnostic=study.problem(Rejected("unverified_transport"),result)
            self.assertEqual(diagnostic,dict(category=reason if reason=="context_limit" else "unknown",
                      presented=True,terminal=False,measured=False))
            self.assertNotIn("opaque",str(result))
            self.assertNotIn("opaque",str(diagnostic))
        self.assertEqual(study.problem(TimeoutError(),None),dict(category="time_limit"))

    def test_manual_slot_cannot_forget_the_uncertain_hold_or_run_twice(self):
        import json
        from experiments.last_terra import validate_seal
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            def write(name,value):
                with (path/name).open("x") as f:
                    (path/name).chmod(0o600)
                    f.write(value if type(value) is str else json.dumps(value))
            digest=hashed("original")
            write("authority",dict(pack=digest,synthetic=True,automatic_resume=False,started=1,
                   until=3601,deadline=3601,max_calls=24,terra=study.TERRA,
                   flash=study.FLASH,release="sample"))
            totals=dict.fromkeys(study.ROUTE,0)
            for n,(lane,tag,variant) in enumerate(list(study.order())[:23],1):
                hold=study.reserve(lane,totals[lane])
                record=dict(number=n,lane=lane,level=tag,variant=variant,hash=hashed(n),scope="synthetic",
                            deadline=3601,until=3601,release="sample",hold=hold)
                write(f"reserve-{n:02}",record)
                write(f"submit-{n:02}",record["hash"])
                if n==23:
                    break
                record.update(model="gpt-6.1-terra" if lane=="codex" else "deepseek-flash",
                     usage=dict(in_tok=100,out_tok=10,cached=0,uncached=100),retries=0,status="terminal")
                record["charge"]=study.charge(lane,record,hold)
                totals[lane]+=record["charge"]
                write(f"settle-{n:02}",record)
            write("halt",dict(number=23,lane="codex",level="512",at=31,automatic_retry=False,
                              reserved=study.TERRA_HOLD,settled=totals))
            _,used,hold=validate_seal(path,digest)
            self.assertEqual(hold,study.TERRA_HOLD)
            self.assertEqual(used["codex"],totals["codex"]+hold)
            self.assertEqual(used["deepseek"],totals["deepseek"])
            with self.assertRaises(Rejected):
                validate_seal(path,hashed("changed"))
            last=dict(record,number=24,level="470000",hash=hashed(24),parent=digest,
                      prior_including_holds=used)
            write("reserve-24",last)
            with self.assertRaises(Rejected):
                validate_seal(path,digest)
            with self.assertRaises(Rejected):
                validate_seal(path,digest,supplement=True)
            write("submit-24",hashed(24))
            write("final-24",dict(status="unknown",prior=used,hold=hold,retry=False,at=40))
            _,extra,again=validate_seal(path,digest,supplement=True)
            self.assertEqual(extra["codex"],totals["codex"]+hold*2)
            self.assertEqual(again,hold)
            write("reserve-25",{})
            with self.assertRaises(Rejected):
                validate_seal(path,digest,supplement=True)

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
