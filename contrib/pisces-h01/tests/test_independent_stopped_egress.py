"""Synthetic scheduler probe for separate egress and cognition permissions."""
import dataclasses
from types import SimpleNamespace
from continuity_fixture import AsyncCase,invoke
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.communication import CONVERSATION
from pisces_h01.continuity.threads import Threads
from pisces_h01.codec import Rejected
import asyncio
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.journal import change,uuid4,replay
from pisces_h01.continuity.native import Slice

class StoppedEgress(AsyncCase):
 def exercise(self,mode):
    async def run(j,t,g,p):
      sent=[];assigned=[];ready_reads=[]
      async def step(tid):
        sid=uuid4();j.emit("focus.acquired",[change("service",sid,None,
                     dict(owner=j.epoch,state="active",segment=sid,thread=tid,role="monolith",at=j.clock()))])
        # A real synthetic Gateway request and settled receipt, not an
        # external model call or handcounted native stretch.
        out=await g.submit(dataclasses.replace(invoke(tid),segment=sid));self.assertTrue(out.usable)
        sent.append(out.id);old=j.get("service",sid)
        j.emit("focus.yielded",[change("service",sid,old,dict(old.data,state="closed",run=None,
            code=0,units=[out.id],jobs=[],errors=[],reason="local_final"))],[old.ref])
        return Slice(sid,"monolith",tid,None,0,[out.id],[],[],"local_final")
      h=SimpleNamespace(g=g,authorize=None,watcher=True,closed=False,launches={},
                wake=__import__('asyncio').Event(),step=step,broker=SimpleNamespace(running={}))
      queued=[dict(version=2,author=t)]
      def ready():ready_reads.append(1);return queued
      async def assign(tid):
        assigned.append(tid);return 2
      dm=SimpleNamespace(host=h,error=None,pending_dm=mode=='pending',ready=ready,
          outbound=SimpleNamespace(ready=lambda:[],working=None),
          acting=SimpleNamespace(locked=lambda:False),assign=assign)
      owner=Cognition(h,direct=dm)
      if mode in ("scoped","pending","force_after_scoped"):
        await g.control("stop","responder")
        self.assertEqual(g.controls.status('responder'),'role_stopped')
        self.assertFalse(g.controls.status('monolith') or g.controls.status())
      if mode=="force_after_scoped":
        await g.control("force")
      self.assertIn(t,owner.eligible_threads())
      await owner.opportunity()
      print(mode,"runnable",owner.eligible_threads(),"started",owner.started,"foreground",bool(owner.foreground),
           "queued",len(queued),"assignments",len(assigned),"ready_reads",len(ready_reads),flush=True)
      if mode in ("pending","force_after_scoped"):
        self.assertIsNone(owner.foreground)
        self.assertEqual(owner.started,0)
        self.assertFalse(sent or p.calls)
      else:
        self.assertIsNotNone(owner.foreground)
        await owner.foreground
        await owner.finish()
        self.assertEqual((owner.started,owner.ended),(1,1))
        self.assertEqual(len(sent),1)
        self.assertEqual([call[0].envelope["role"] for call in p.calls],["monolith"])
        self.assertEqual(assigned,[t] if mode=="active" else [])
        self.assertEqual(owner.mail_version,2 if mode=="active" else None)
      # Giving ordinary cognition an opportunity never settles the queued
      # reply, assigns an egress lease while stopped or sends a message.
      self.assertEqual(queued,[dict(version=2,author=t)])
      self.assertFalse(g.ledger.pending())
      self.assertEqual(replay(self.control).checksum(),j.checksum())
    self.drive(run,paired_dm=True,options=dict(workspace=True),scheduling=Scheduling(shared_mind=True,unified_agency=True))
 def test_unified_stopped_responder_with_queued_mail_does_not_veto_ordinary(self):self.exercise("scoped")
 def test_fresh_active_grant_still_assigns_queued_mail(self):self.exercise("active")
 def test_stopped_role_does_not_cancel_actual_pending_delivery(self):self.exercise("pending")
 def test_actual_global_force_remains_stop(self):self.exercise("force_after_scoped")

 def test_existing_wrong_author_cannot_reclaim_signed_queue(self):
    async def run(j,t,g,p):
      other=Threads(j).open("Other lawful work")
      correspondence=Threads(j).open("Dedicated communication fixture")
      token=uuid4();version=g.inbox.deps.version(CONVERSATION)
      j.emit("reply.queued",[change("reply",token,None,dict(id=token,grant=j.grant,epoch=j.epoch,thread=correspondence,state="queued",version=version,lease=None,ordinal=1,author=t))])
      dm=SimpleNamespace(j=j,g=g,thread=correspondence,change=asyncio.Lock(),error=None,pending_dm=False)
      dm.ready=lambda:Paired.ready(dm)
      self.assertEqual([r['id'] for r in dm.ready()],[token])
      # Legitimate scheduler reassignment in an active fresh scope.
      self.assertEqual(await Paired.assign(dm,other),version)
      with self.assertRaisesRegex(Rejected,'superseded'):
        await Paired.assign(dm,t,expected=token)
      self.assertEqual(j.get('reply',token).data['author'],other)
      self.assertEqual(j.get('reply',token).data['state'],'queued')
      self.assertFalse(p.calls or g.ledger.pending())
      self.assertEqual(replay(self.control).checksum(),j.checksum())
    self.drive(run,paired_dm=True,options=dict(workspace=True),scheduling=Scheduling(shared_mind=True,unified_agency=True))

 def test_signed_queued_mail_untouched_after_ordinary_cognition(self):
    from test_scheduler_consolidation import Dynamic
    async def run(j,t,g,p):
      correspondence=Threads(j).open("Dedicated communication fixture")
      token=uuid4();version=g.inbox.deps.version(CONVERSATION)
      j.emit("reply.queued",[change("reply",token,None,dict(id=token,grant=j.grant,epoch=j.epoch,thread=correspondence,state="queued",version=version,lease=None,ordinal=1,author=t))])
      before=j.get("reply",token).ref
      h=Dynamic.host(self,g)
      dm=SimpleNamespace(j=j,g=g,thread=correspondence,host=h,change=asyncio.Lock(),error=None,pending_dm=False,
                         outbound=SimpleNamespace(ready=lambda:[],working=None),acting=SimpleNamespace(locked=lambda:False))
      dm.ready=lambda:Paired.ready(dm)
      async def assign(tid):return await Paired.assign(dm,tid)
      dm.assign=assign
      owner=Cognition(h,direct=dm)
      # Ensure the ordinary thread really is the chosen one, not mail author change.
      owner.eligible_threads=lambda:[t]
      await g.control("stop","responder")
      await owner.opportunity()
      self.assertIsNotNone(owner.foreground)
      await owner.foreground
      await owner.finish()
      self.assertEqual((owner.started,owner.ended),(1,1))
      self.assertEqual(j.get("reply",token).ref,before)
      self.assertEqual([v["id"] for v in dm.ready()],[token])
      self.assertFalse(p.calls or g.ledger.pending())
      self.assertEqual(replay(self.control).checksum(),j.checksum())
    self.drive(run,paired_dm=True,options=dict(workspace=True),scheduling=Scheduling(shared_mind=True,unified_agency=True))
