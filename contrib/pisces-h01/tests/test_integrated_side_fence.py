"""Pre-admission decline is distinct from uncertain/mismatched signed evidence."""
import asyncio
from types import SimpleNamespace
from unittest.mock import patch
from continuity_fixture import AsyncCase,invoke
from pisces_h01.codec import Rejected
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.parked_read import Loan,ReadLoanAdmissionDeclined
from pisces_h01.continuity.journal import uuid4

class SideFence(AsyncCase):
    def test_typed_decline_only_without_unit_and_cancel_clears_transient(self):
        async def run(j,tid,g,p):
            # This harness isolates trusted admission exception classification;
            # actual physical lease and egress paths are separately exercised.
            owner=SimpleNamespace(g=g,side_loan=None,side_task=None,j=j,started=1,ended=0)
            segment=uuid4()
            loan=Loan(owner,None,tid,segment,uuid4(),uuid4(),uuid4(),(tid,),"test",0)
            owner.side_loan=loan
            async def attempt(code):
                def decline(*_a,**_kw):raise Rejected(code)
                with patch.object(g,"enqueue",side_effect=decline):
                    await g.submit_read_loan(invoke(tid),loan)
            with self.assertRaises(ReadLoanAdmissionDeclined):
                await attempt("park_ended")
            for code in ("side_binding","invalid_manifest","unknown_error"):
                with self.assertRaises(Rejected) as raised:
                    await attempt(code)
                self.assertIsNot(type(raised.exception),ReadLoanAdmissionDeclined)
            # Only a typed genuine decline permits finish_side to do nothing.
            owner.side_task=asyncio.create_task(attempt("park_ended"))
            await asyncio.wait([owner.side_task])
            await Cognition.finish_side(owner)
            self.assertIsNone(owner.side_task);self.assertIsNone(owner.side_loan)
            self.assertEqual((owner.started,owner.ended),(1,0))
            owner.side_loan=loan
            owner.side_task=asyncio.create_task(asyncio.sleep(30))
            owner.side_task.cancel()
            await asyncio.gather(owner.side_task,return_exceptions=True)
            await Cognition.finish_side(owner)
            self.assertIsNone(owner.side_task);self.assertIsNone(owner.side_loan)
            self.assertEqual((owner.started,owner.ended),(1,0))
            self.assertFalse(j.items("unit"))
        self.drive(run)
