"""Synchronous policy equivalence and measured dynamic duplicate work."""
import asyncio
from itertools import product
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from continuity_fixture import AsyncCase,invoke
from pisces_h01.codec import Rejected
from pisces_h01.continuity import cognitiond
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.gateway import Pending
from pisces_h01.continuity.journal import change,replay,uuid4
from pisces_h01.continuity.native import Slice
from pisces_h01.continuity.scheduler import Scheduling


# Exact stock method retained only as a comparison oracle.
def legacy_stop_reason(self):
    control = self.controls.status()
    if control or self.done:
        return control or self.done
    if self.g.draining:
        return "drain"
    if self.foreground or self.h.launches or self.g.active or self.g.admitting:
        return None
    if cognitiond.needs_reconciliation(self.j):
        return "reconciliation_required"
    if not self.g.ledger.remaining():
        return "budget"
    if self.grant.terra_spent is not None and not self.g.ledger.report()["providers"]["codex"]["left"]:
        return "budget"
    if not self.controls.room("monolith") and (not self.dm or
            self.controls.status("responder") or not self.controls.room("responder")):
        return "time_margin"
    if self.cfg.unified_agency and self.controls.status("monolith"):
        return "monolith_stopped"
    if self.cfg.unified_agency and not self.controls.room("monolith"):
        return "time_margin"
    if self.cfg.unified_agency and self.started>=self.grant.rounds:
        return "rounds"
    if (self.dm and not self.controls.status("responder") and not self.dm.error and
            (self.dm.ready() or self.dm.outbound.ready() or self.dm.outbound.working
             or self.dm.acting.locked() or self.dm.pending_dm)):
        return None
    if self.started>=self.grant.rounds:
        return "rounds"
    if self.controls.status("monolith") and not self.dm:
        return "monolith_stopped"
    if not self.dm:
        if self.until_rest-self.controls.monotonic()>=self.controls.left()/1000:
            return "time_margin"
        if not self.cfg.exploration and not self.candidates()[0]:
            return "quiet"
    return None


class DecisionEquivalence(TestCase):
    def fixture(self,paired,unified,mono_room,resp_room,mono_stop,resp_stop,
                rounds,ready,outbound,working,acting,pending,error,rest,explore,eligible):
        dm=(SimpleNamespace(error=error,ready=lambda:[1] if ready else [],
                  outbound=SimpleNamespace(ready=lambda:[1] if outbound else [],working=working),
                  acting=SimpleNamespace(locked=lambda:acting),pending_dm=pending) if paired else None)
        controls=SimpleNamespace(status=lambda role=None: (
                 "role_stopped" if (role=="monolith" and mono_stop or
                                    role=="responder" and resp_stop) else None),
                 scoped_stopped=lambda role:False,
                 room=lambda role:mono_room if role=="monolith" else resp_room,
                 monotonic=lambda:0,left=lambda:1000)
        ledger=SimpleNamespace(remaining=lambda:1,report=lambda:dict(providers={"codex":{"left":1}}))
        obj=SimpleNamespace(controls=controls,done=None,dm=dm,
                  cfg=SimpleNamespace(unified_agency=unified,exploration=explore,
                                      listen_when_idle=False),
                  grant=SimpleNamespace(terra_spent=None,rounds=1,event_dm=False),started=int(rounds),
                  g=SimpleNamespace(draining=False,active=None,admitting=False,ledger=ledger),
                  h=SimpleNamespace(launches={}),foreground=None,j=None,until_rest=1 if rest else 0,
                  candidates=lambda:([1] if eligible else [],int(eligible)),
                  eligible_threads=lambda:[1] if eligible else [])
        obj._outbound_busy=lambda:Cognition._outbound_busy(obj)
        return obj

    def test_all_static_mail_role_time_round_and_quiet_combinations(self):
        count=0
        with patch.object(cognitiond,"needs_reconciliation",return_value=False):
            for facts in product((False,True),repeat=16):
                obj=self.fixture(*facts)
                self.assertEqual(Cognition.stop_reason(obj),legacy_stop_reason(obj),facts)
                count+=1
        self.assertEqual(count,65536)

    def test_event_inbox_cannot_extend_the_author_or_require_a_reply(self):
        # A paired event gives the ordinary author new information. No
        # responder capacity, activity or queued input can buy another turn.
        def unexpected_mail_check():
            self.fail("event mode consulted an independent reply queue")

        count=0
        with patch.object(cognitiond,"needs_reconciliation",return_value=False):
            for facts in product((False,True),repeat=14):
                obj=self.fixture(True,False,*facts)
                obj.grant.event_dm=True
                room,_,stopped,_,rounds=facts[:5]
                expected=("time_margin" if not room else "monolith_stopped" if stopped
                          else "rounds" if rounds else None)
                self.assertEqual(Cognition.stop_reason(obj,unexpected_mail_check),expected,facts)
                count+=1
        self.assertEqual(count,16384)

    def test_real_stop_precedence_not_weakened_by_mail(self):
        for case in ("control","drain","active","reconciliation","budget","terra_budget","done"):
            with self.subTest(case=case):
                x=self.fixture(True,True,True,True,False,False,False,
                         True,True,True,True,True,False,False,True,True)
                if case=="control":
                    x.controls.status=lambda role=None:"force"
                elif case=="drain":
                    x.g.draining=True
                elif case=="active":
                    x.g.active=object()
                elif case=="budget":
                    x.g.ledger.remaining=lambda:0
                elif case=="terra_budget":
                    x.grant.terra_spent=1
                    x.g.ledger.report=lambda:dict(providers={"codex":{"left":0}})
                elif case=="done":
                    x.done="controller_error"
                with patch.object(cognitiond,"needs_reconciliation",return_value=case=="reconciliation"):
                    self.assertEqual(Cognition.stop_reason(x),legacy_stop_reason(x))


class Dynamic(AsyncCase):
    def host(self,g):
        async def step(tid):
            j=g.j
            sid=uuid4()
            j.emit("focus.acquired",[change("service",sid,None,
                   dict(owner=j.epoch,state="active",segment=sid,
                        thread=tid,role="monolith",at=j.clock()))])
            old=j.get("service",sid)
            j.emit("focus.yielded",[change("service",sid,old,
                   dict(old.data,state="closed",run=None,code=0,units=[],jobs=[],errors=[],
                        reason="local_final"))],[old.ref])
            return Slice(sid,"monolith",tid,None,0,[],[],[],"local_final")
        return SimpleNamespace(g=g,authorize=None,watcher=True,closed=False,launches={},
                    wake=asyncio.Event(),step=step,broker=SimpleNamespace(running={}))

    def test_quiet_probe_does_not_weight_then_admission_weights_once(self):
        async def run(j,t,g,p):
            owner=Cognition(self.host(g))
            board=g.compiler.workspace
            original=board.weight
            weights=[]
            def weight(tid):
                weights.append(tid)
                return original(tid)
            with patch.object(board,"weight",weight):
                self.assertIsNone(owner.stop_reason())
                quiet=len(weights)
                await owner.opportunity()
                total=len(weights)
                self.assertIsNotNone(owner.foreground)
                await owner.foreground
                await owner.finish()
            self.assertEqual((owner.started,owner.ended),(1,1))
            self.assertFalse(p.calls or g.ledger.pending())
            self.assertEqual(replay(self.control).checksum(),j.checksum())
            self.assertEqual((quiet,total),(0,1),"candidate weight calls: quiet,total")
        self.drive(run,options=dict(workspace=True),scheduling=Scheduling(exploration=False))

    def test_unified_mail_ready_read_once_then_same_thread_launches(self):
        async def run(j,t,g,p):
            h=self.host(g)
            reads=[]
            def ready():
                reads.append(1)
                return [dict(version=2,author=t)]
            async def assign(tid):
                self.assertEqual(tid,t)
                return 2
            dm=SimpleNamespace(host=h,error=None,pending_dm=False,ready=ready,
                    outbound=SimpleNamespace(ready=lambda:[],working=None),
                    acting=SimpleNamespace(locked=lambda:False),assign=assign)
            owner=Cognition(h,direct=dm)
            await owner.opportunity()
            self.assertEqual(owner.mail_version,2)
            self.assertIsNotNone(owner.foreground)
            await owner.foreground
            await owner.finish()
            self.assertEqual((owner.started,owner.ended),(1,1))
            self.assertFalse(p.calls or g.ledger.pending())
            self.assertEqual(len(reads),1,"ready calls within one opportunity")
        self.drive(run,paired_dm=True,options=dict(workspace=True),
                   scheduling=Scheduling(shared_mind=True,unified_agency=True))

    def test_gateway_rejected_item_reads_its_role_status_once(self):
        # Unchanged Gateway behavior: its two static call sites are mutually
        # exclusive due to drain short-circuit. Not a claimed improvement.
        async def run(j,t,g,p):
            count=[]
            original=g.controls.status
            def status(role=None):
                count.append(role)
                return original(role)
            future=asyncio.get_running_loop().create_future()
            g.queue.append(Pending(uuid4(),invoke(t),future,j.clock()))
            g.controls.stop("stop","monolith")
            with patch.object(g.controls,"status",status):
                _,item=g._pick()
            self.assertIsNone(item)
            self.assertEqual(count,["monolith"])
            with self.assertRaisesRegex(Rejected,"not_permitted"):
                await future
            self.assertFalse(p.calls)
        self.drive(run)
