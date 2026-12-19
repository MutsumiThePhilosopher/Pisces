"""Only counted usage and finite, verified time differences may leave the reader."""
from copy import deepcopy
import unittest

from pisces_h01.codec import Rejected, canonical
from sandbox import telemetry as t


class Ledger(unittest.TestCase):
    def sample(self,state="delivered"):
        def row(kind,ms,**fields):
            return dict(type=kind,ts=f"2026-11-17T15:00:00.{ms:03}Z",**fields)
        steps=[row("message",100,step_id="a",content="sensitive"),
               row("observation",320,trigger_step="a",source="responder",
                   decision="no-reply" if state=="no-reply" else "replied")]
        if state!="no-reply":
            steps.insert(1,row("message",300,reply_to="a",content="sensitive"))
            steps.append(row("delivery",410,status=state))
        steps.append(row("final",800,run_id="r",llm_s=1))
        rec=dict(state="dialog",checkpoint=1,reserved=2,in_tok=30,out_tok=12,slack=state)
        ledger=[dict(in_tok=20,out_tok=4,run_id="r",think_tok=3),
                dict(in_tok=10,out_tok=8,h01_effort="low",h01_request_ms=211)]
        result=t.measure(rec,steps,ledger,{"r"})
        return rec,t.checked([result],[rec])[0]

    def test_T09_T11_missing_is_not_zero_and_old_grants_have_no_invented_effort(self):
        rec,row=self.sample()
        self.assertEqual(row["native"]["efforts"],[None])
        self.assertIsNone(row["native"]["request_ms"])
        self.assertEqual(row["native"]["think_tok"],3)
        self.assertIsNone(row["auxiliary"]["think_tok"])
        self.assertNotIn("sensitive",canonical(row))
        self.assertEqual(row["native"]["out_tok"]+row["auxiliary"]["out_tok"],12)
        self.assertEqual(t.usage([dict(in_tok=11,out_tok=3,think_tok=0)])["think_tok"],0)
        with self.assertRaises(Rejected):
            t.usage([dict(in_tok=11,out_tok=3,estimated=True)])
        with self.assertRaises(Rejected):
            t.usage([dict(in_tok=11,out_tok=3,h01_effort="unspecified")])

    def test_T08_T09_actual_notice_not_read_time(self):
        _,row=self.sample()
        self.assertEqual(row["latency"],dict(result="delivered",decision_ms=220,reply_ms=200,
                         delivery_ms=110,ack_ms=310,remaining_ms=390,before_final=True))
        for outcome in ("failed","unconfirmed","no-reply","skipped","simulated"):
            rec,row=self.sample(outcome)
            self.assertIsNone(row["latency"]["ack_ms"])
            row["latency"]["ack_ms"]=310
            with self.assertRaises(Rejected):
                t.checked([row],[rec])
        self.assertIsNone(t.delta(dict(ts="2026-12-18T00:00:01Z"),dict(ts="2026-12-18T00:00:00Z")))
        self.assertIsNone(t.delta({},{}))

    def test_T12_reject_reader_side_text_coercions_and_mismatched_receipts(self):
        rec,body=self.sample()
        for area,k,v in (("latency","result","other"),("latency","debug","value"),
                         ("latency","ack_ms",211),("latency","reply_ms",-2),
                         ("native","labels",["hello"]),("native","efforts",["unsupported"]),
                         ("native","calls",True),("native","out_tok",3),
                         ("auxiliary","request_ms",270001)):
            altered=deepcopy(body)
            altered[area][k]=v
            with self.assertRaises(Rejected):
                t.checked([altered],[rec])
        for edit in (dict(checkpoint=2),dict(unmetered=1),dict(kind="completed"),dict(comment="text")):
            with self.assertRaises(Rejected):
                t.checked([dict(body,**edit)],[rec])
