"""Real signed journal and local mock provider; no production or real model."""
import asyncio
from types import SimpleNamespace
from unittest.mock import patch

from continuity_fixture import AsyncCase, Provider, invoke
from pisces_h01.codec import Rejected
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.policy import MIXED
from pisces_h01.continuity.providers.tariff import companion
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
import test_scheduler_consolidation as fixtures


class ShadowState(AsyncCase):
    def test_authorization_follows_actual_task_through_completion_and_retirement(self):
        async def run(j,t,g,p):
            h=fixtures.Dynamic.host(self,g)
            owner=Cognition(h)
            other=Threads(j).open("Another")
            for tid in (t,other):
                with self.assertRaisesRegex(Rejected,"no_autonomous_lease"):
                    owner.authorize(tid,"monolith")
            await owner.opportunity()
            live=owner.current[0]
            denied=other if live==t else t
            owner.authorize(live,"monolith")
            owner.authorize(live,"recap")
            with self.assertRaisesRegex(Rejected,"no_autonomous_lease"):
                owner.authorize(denied,"monolith")
            await owner.foreground
            owner.authorize(live,"monolith")  # task completion alone was not retirement
            await owner.finish()
            with self.assertRaisesRegex(Rejected,"no_autonomous_lease"):
                owner.authorize(live,"monolith")
            self.assertNotIn("allowed",vars(owner))
            self.assertNotIn("flash_exploration",vars(owner))
            self.assertFalse(p.calls or g.ledger.pending())
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,options=dict(workspace=True))

    def test_reply_and_borrowed_followup_authorization_not_tied_to_foreground(self):
        async def run(j,t,g,p):
            h=fixtures.Dynamic.host(self,g)
            other=Threads(j).open("Borrowed")
            denied=[]
            def previous(tid,role):
                if role=="auxiliary":
                    denied.append(tid)
                    raise Rejected("prior_gate")
            h.authorize=previous
            dm=SimpleNamespace(host=h,thread=t,outbound=SimpleNamespace(working=other))
            owner=Cognition(h,direct=dm)
            for role in ("responder","notes"):
                owner.authorize(t,role)
                with self.assertRaisesRegex(Rejected,"unpaired"):
                    owner.authorize(other,role)
            for role in ("monolith","recap"):
                owner.authorize(other,role)
                with self.assertRaisesRegex(Rejected,"no_autonomous_lease"):
                    owner.authorize(t,role)
            with self.assertRaisesRegex(Rejected,"prior_gate"):
                owner.authorize(other,"auxiliary")
            self.assertEqual(denied,[other])
            dm.outbound.working=None
            with self.assertRaisesRegex(Rejected,"no_autonomous_lease"):
                owner.authorize(other,"monolith")
            self.assertFalse(p.calls)
        self.drive(run,paired_dm=True,followups=True,options=dict(workspace=True))

    def test_signed_flash_marker_is_reused_after_actual_first_launch(self):
        async def run(j,t,g,p):
            h=fixtures.Dynamic.host(self,g)
            dm=SimpleNamespace(host=h,error=None,pending_dm=False,ready=lambda:[],
                      outbound=SimpleNamespace(ready=lambda:[],working=None),
                      acting=SimpleNamespace(locked=lambda:False))
            owner=Cognition(h,direct=dm)
            self.assertIsNone(owner.flash_exploration)
            await owner.opportunity()
            first=owner.current[0]
            self.assertNotEqual(first,t)
            self.assertEqual(owner.flash_exploration,first)
            self.assertEqual(j.get("runtime",g.grant.id).data["flash_exploration"],first)
            self.assertTrue((await g.submit(invoke(first))).usable)
            self.assertEqual(len(g.providers["deepseek"].calls),1)
            self.assertFalse(p.calls)
            await owner.foreground
            await owner.finish()
            self.assertEqual(owner.flash_exploration,first)
            tr=j.get("thread",first)
            Threads(j).transition(first,tr.version,"dormant","repeated_material")
            owner.until_rest=g.controls.monotonic()
            await owner.opportunity()
            self.assertEqual(owner.current[0],t)
            self.assertEqual(owner.flash_exploration,first)
            self.assertEqual(j.get("runtime",g.grant.id).data["flash_exploration"],first)
            self.assertTrue((await g.submit(invoke(t))).usable)
            self.assertEqual(len(p.calls),1)
            await owner.foreground
            await owner.finish()
            self.assertEqual((owner.started,owner.ended),(2,2))
            self.assertFalse(g.ledger.pending())
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,calls=8,paired_dm=True,policy_version=MIXED,
                   extra=(Provider(companion(6,"synthetic")),),
                   options=dict(workspace=True),rounds=2)

    def test_abandoned_admission_is_not_a_live_authorization_or_flash_launch(self):
        async def run(j,t,g,p):
            h=fixtures.Dynamic.host(self,g)
            dm=SimpleNamespace(host=h,error=None,pending_dm=False,ready=lambda:[],
                      outbound=SimpleNamespace(ready=lambda:[],working=None),
                      acting=SimpleNamespace(locked=lambda:False))
            owner=Cognition(h,direct=dm)
            # The already-published focus is real; the actual launch never happened.
            original=owner._foreground_authorized
            n=0
            def guard():
                nonlocal n
                n+=1
                if n==2:
                    g.controls.stop("stop","monolith")
                return original()
            with patch.object(owner,"_foreground_authorized",guard):
                self.assertEqual(await owner.opportunity(),"role_stopped")
            runtime=j.get("runtime",g.grant.id).data
            self.assertEqual((runtime["state"],runtime["started"]),("released",0))
            self.assertEqual(runtime["flash_exploration"],runtime["subject"])
            self.assertIsNone(owner.flash_exploration)
            with self.assertRaisesRegex(Rejected,"no_autonomous_lease"):
                owner.authorize(runtime["subject"],"monolith")
            self.assertFalse(p.calls or g.providers["deepseek"].calls or g.ledger.pending())
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,calls=8,paired_dm=True,policy_version=MIXED,
                   extra=(Provider(companion(6,"synthetic")),),
                   options=dict(workspace=True),rounds=2)
