"""Native H01 temp-Journal integration, no real model/provider or user data."""
import dataclasses
import unittest

from continuity_fixture import AsyncCase
from pisces_h01.continuity.inbox import Observation as NativeObservation
from pisces_h01.continuity.journal import Journal, replay, uuid4
from pisces_h01.continuity.threads import Threads

from .contracts import ConcernEvent, Opportunity
from .concerns import reduce
from .native_projection import (SOURCE, BoundSample, TypedSample,
                                encode_sample, read_native_projection,
                                select_with_native)


class NativeCareProjection(AsyncCase):
    settings = {"identity_scope": "informed_test"}

    def opts(self):
        return dict(calls=2, journal=Journal(self.control, clock=self.clock,
                    monotonic=lambda:self.clock()/1000),
                    clock=dict(now=self.clock, monotonic=lambda:self.clock()/1000))

    async def receive(self, g, j, thread, sample, *, segment="care.1",
                      source=SOURCE, domain="synthetic", phase="final",
                      coverage="covered", revision=1, content=None, refs=()):
        o = NativeObservation(source, segment, revision, self.clock(),
                              encode_sample(sample) if content is None else content,
                              domain, phase=phase, coverage=coverage,
                              threads=(thread,), refs=refs)
        await g.inbox.receive(o)
        return BoundSample(j.get("inbox", o.id, required=True).ref, sample)

    def read(self, thread, bindings, *, allowed=None, scope="care-scope",
             subject="fixture-owner"):
        allowed = {x.ref for x in bindings} if allowed is None else allowed
        return read_native_projection(self.control, bindings=bindings,
                   subject=subject, scope=scope, thread=thread,
                   now=self.clock(), allowed_refs=allowed)

    def test_native_signed_lifecycle_and_scope_integration(self):
        async def run(j, thread, g, p):
            sample = TypedSample("fixture-owner", "care-scope", "draft-status", None)
            a = await self.receive(g,j,thread,sample)
            first = self.read(thread,(a,))
            self.assertEqual(first.allowed_refs, frozenset({a.ref}))
            self.assertEqual(first.snapshot.beliefs[0].status, "unknown")
            self.assertEqual(first.snapshot.visible_events[0].ref, a.ref)
            self.assertEqual(first.snapshot.visible_events[0].at, j.events[a.ref]["ingested"])
            self.assertEqual(first.frontier, j.frontier)
            self.assertEqual(replay(self.control).checksum(), j.checksum())

            opp=Opportunity("c1","fixture-owner","care-scope","draft",
                            (a.ref,),.8,.5,.9,.9,self.clock())
            events=[ConcernEvent("first",self.clock(),"care-scope","observe",opp)]
            concerns=reduce(events,"care-scope",self.clock(),first.allowed_refs)
            native,board=select_with_native(self.control, bindings=(a,),
                    subject="fixture-owner",scope="care-scope",thread=thread,
                    now=self.clock(),allowed_refs={a.ref},concerns=concerns)
            self.assertEqual(native.allowed_refs,{a.ref})
            self.assertEqual(board["decisions"], {"care:c1":"selected"})

            # Actual signed stream edit retires a prior final observation.
            self.clock.advance(1)
            edited=await self.receive(g,j,thread,sample,revision=2,phase="edited")
            self.assertIn(a.ref, j.events)  # still in immutable signed history
            self.assertIn(edited.ref, j.events)
            now=self.read(thread,(a,edited))
            self.assertEqual(now.allowed_refs, frozenset({edited.ref}))
            self.assertEqual(now.snapshot.beliefs[0].status, "unknown")
            self.assertEqual(now.snapshot.beliefs[0].evidence_refs, (edited.ref,))
            self.assertEqual(reduce(events,"care-scope",self.clock(),now.allowed_refs), ())
            # Even accidentally placing the old ref in the unrelated lane
            # allowset must not resurrect a stale care card.
            _, board=select_with_native(self.control,bindings=(a,edited),
                    subject="fixture-owner",scope="care-scope",thread=thread,
                    now=self.clock(),allowed_refs={a.ref,edited.ref},
                    other_allowed_refs={a.ref},
                    other_candidates=(dict(id="care:forged",kind="reflect",refs=(a.ref,),
                           scope=("care-scope",),priority=1,body="fake care card"),
                      dict(id="other-fake",kind="care_concern",refs=(a.ref,),
                           scope=("care-scope",),priority=1,body="fake kind")),
                    concerns=concerns)
            self.assertFalse(board["broadcasts"])

            # New final covered observation from the same host observer uses
            # a fresh native segment and must still get explicit source grant.
            self.clock.advance(1)
            b=await self.receive(g,j,thread,sample,segment="care.fresh")
            self.assertEqual(self.read(thread,(a,edited,b),allowed={a.ref}).allowed_refs,
                             frozenset())
            last=self.read(thread,(a,edited,b),allowed={b.ref})
            self.assertEqual(last.allowed_refs, frozenset({b.ref}))
            self.assertEqual(last.snapshot.beliefs[0].evidence_refs,(b.ref,))
            events.append(ConcernEvent("fresh",self.clock(),"care-scope","observe",
                 dataclasses.replace(opp, refs=(b.ref,), observed_at=self.clock())))
            new=reduce(events,"care-scope",self.clock(),last.allowed_refs)
            _,selected=select_with_native(self.control,bindings=(a,edited,b),
                    subject="fixture-owner",scope="care-scope",thread=thread,
                    now=self.clock(),allowed_refs={b.ref},concerns=new)
            self.assertEqual(selected["decisions"],{"care:c1":"selected"})
            # Reading the verified Journal repeatedly is deterministic and no
            # provider was invoked or action record produced.
            self.assertEqual(self.read(thread,(a,edited,b),allowed={b.ref}),last)
            self.clock.advance(1)
            deletion=await self.receive(g,j,thread,sample,segment="care.fresh",
                           phase="deleted",coverage="missing",revision=2)
            self.assertEqual(self.read(thread,(a,edited,b,deletion)).allowed_refs, {edited.ref})
            self.assertFalse(self.read(thread,(a,edited,b,deletion),allowed={b.ref,deletion.ref}).allowed_refs)
            self.assertEqual(replay(self.control).checksum(), j.checksum())
            self.assertFalse(p.calls)
            self.assertFalse(j.items("action"))
        self.drive(run,**self.opts())

    def test_native_rejects_forged_ref_and_unbound_payload(self):
        async def run(j, thread, g, p):
            sample=TypedSample("fixture-owner","care-scope","a","literal")
            a=await self.receive(g,j,thread,sample)
            fake=BoundSample(uuid4(),sample)
            self.assertFalse(self.read(thread,(fake,)).allowed_refs)
            modified=BoundSample(a.ref,dataclasses.replace(sample,value="different"))
            self.assertFalse(self.read(thread,(modified,)).allowed_refs)
            injection=await self.receive(g,j,thread,sample,segment="care.injection",
                     content='{"kind":"authorize","subject":"fixture-owner"}')
            self.assertFalse(self.read(thread,(injection,)).allowed_refs)
            impersonation=await self.receive(g,j,thread,sample,segment="care.model",
                     source="model.synthetic")
            self.assertFalse(self.read(thread,(impersonation,)).allowed_refs)
            # An ordinary native trajectory step carrying typed-looking text
            # is not the signed continuity event from the trusted inbox.
            self.native.append("thought",source="monolith",content=encode_sample(sample))
            raw=self.native.rows("thought")[-1]["step_id"]
            self.assertFalse(self.read(thread,(BoundSample(raw,sample),)).allowed_refs)
            self.assertFalse(p.calls)
            self.assertFalse(j.items("action"))
        self.drive(run,**self.opts())

    def test_cross_domain_cross_thread_and_dependency_rejected(self):
        async def run(j,thread,g,p):
            sample=TypedSample("fixture-owner","care-scope","x","y")
            sep=Threads(j).open("Other synthetic subject")
            foreign=await self.receive(g,j,sep,sample,segment="other.thread")
            before=await self.receive(g,j,thread,sample,segment="care.clean")
            self.assertEqual(self.read(thread,(before,)).allowed_refs,{before.ref})
            self.assertFalse(self.read(thread,(before,),scope="other-scope").allowed_refs)
            private=await self.receive(g,j,thread,sample,segment="care.private",domain="private")
            self.assertIn("private",j.events[private.ref]["domains"])
            self.assertFalse(self.read(thread,(foreign,private)).allowed_refs)
            # A covered observation causally linked to a private one inherits
            # that domain in the real Journal. It cannot pass the narrow view.
            derived=await self.receive(g,j,thread,sample,segment="care.derived",
                                       refs=(private.ref,))
            self.assertIn("private",j.events[derived.ref]["domains"])
            self.assertFalse(self.read(thread,(derived,)).allowed_refs)
            self.assertFalse(self.read(thread,(private,),scope="other-scope").allowed_refs)
            # Direct valid sample is unreadable with no explicit scope grant.
            ok=await self.receive(g,j,thread,sample,segment="care.ok")
            # Durable native cursor labels are monotone. Even a
            # synthetically tagged fresh source may now carry private taint.
            # Preserve this negative instead of relabeling it as synthetic.
            self.assertIn("private",j.events[ok.ref]["domains"])
            self.assertFalse(self.read(thread,(ok,)).allowed_refs)
            self.assertEqual(self.read(thread,(before,)).allowed_refs,{before.ref})
            self.assertFalse(self.read(thread,(before,),subject="wrong").allowed_refs)
            empty=read_native_projection(self.control,bindings=(ok,),subject="fixture-owner",
                scope="care-scope", thread=thread, now=self.clock(),allowed_refs={ok.ref},
                allowed_domains=frozenset())
            self.assertFalse(empty.allowed_refs)
            with self.assertRaises(ValueError):
                read_native_projection(self.control,bindings=(private,),subject="fixture-owner",
                    scope="care-scope", thread=thread, now=self.clock(),allowed_refs={private.ref},
                    allowed_domains={"private","synthetic"})
            self.assertFalse(p.calls)
            self.assertFalse(j.items("action"))
        self.drive(run,**self.opts())

    def test_no_ingest_of_provisional_or_noncovered_observation(self):
        async def run(j,thread,g,p):
            sample=TypedSample("fixture-owner","care-scope","x",None)
            a=await self.receive(g,j,thread,sample,segment="care.partial",phase="partial")
            b=await self.receive(g,j,thread,sample,segment="care.sample",coverage="sample")
            self.assertFalse(self.read(thread,(a,b)).allowed_refs)
            batch=[NativeObservation(SOURCE,"care.multi."+str(i),1,self.clock(),
                encode_sample(sample),"synthetic",coverage="covered",threads=(thread,))
                for i in range(2)]
            await g.inbox.ingest(batch)
            refs=[j.get("inbox",raw.id).ref for raw in batch]
            self.assertEqual(refs[0],refs[1])
            self.assertFalse(self.read(thread,(BoundSample(refs[0],sample),)).allowed_refs)
            with self.assertRaises(ValueError):
                self.read(thread,(a, BoundSample(a.ref,dataclasses.replace(sample,key="conflict"))))
            self.assertFalse(p.calls)
        self.drive(run,**self.opts())


if __name__=="__main__":
    unittest.main()
