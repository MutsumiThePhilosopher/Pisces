"""Use the actual Gateway's adapter-start ledger with two offline providers."""
import sys
from pathlib import Path

project=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(project))
sys.path.insert(0,str(project/"tests"))

from continuity_fixture import AsyncCase, Provider, invoke, message
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.policy import MIXED
from pisces_h01.continuity.providers.tariff import companion
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads

from native_sources import observed, snapshot
from receipts import Receipts, Stale
from shadow import Unit, fingerprint, project, select


class TestNativeSources(AsyncCase):
    def test_first_adapter_preserved_after_revision_second_not_credited(self):
        async def run(j,tid,g,terra):
            other=Threads(j).open("A second reading")
            from dataclasses import replace
            a=replace(message(tid,1,"The east gauge is above the threshold.",
                              affects=("gauge.east",)),threads=(tid,other))
            b=replace(message(tid,2,"A manual mark disputes the east gauge.",
                              affects=("gauge.manual",)),threads=(tid,other))
            ids=(await g.inbox.receive(a),await g.inbox.receive(b))
            sources=snapshot(j,ids)
            self.assertEqual(len(sources),2)
            cards=[dict(id=f"card-{i}",refs=[root],scope=["synthetic"],body={"marker":i})
                   for i,root in enumerate(sources)]
            u=Unit("gauge",tuple(c["id"] for c in cards),("synthetic",),
                   tuple((root,s.revision) for root,s in sources.items()),"evidence",1,
                   payload=fingerprint(cards))
            before={root:s.revision for root,s in sources.items()}
            election=select(cards,[u],before,slots=2,byte_cap=1000)
            first=await g.submit(invoke(tid,depends=("gauge.east","gauge.manual"),
                                        preferred_backend="codex"))
            self.assertTrue(first.usable)
            self.assertEqual(first.receipt.provider,"codex")
            forged=replace(next(iter(sources.values())), revision=99)
            self.assertIsNone(observed(j,first.id,(forged,)))
            event=observed(j,first.id,tuple(sources.values()))
            self.assertIsNotNone(event)
            cache=self.home/"shadow.sqlite"
            r=Receipts(cache)
            try:
                r.put("synthetic",1,election)
                view=project(election,("synthetic",),before)
                self.assertEqual(len(view),1)
                r.acknowledge("synthetic",1,election,"terra",authorized=("synthetic",),
                              live=before,observed=view)
            finally:
                r.close()
            edit=replace(a,revision=2,phase="edited",content="Calibration invalidates the east reading.")
            new=await g.inbox.receive(edit)
            current=snapshot(j,(*ids,new))
            self.assertEqual(set(current),set(sources))
            after={root:s.revision for root,s in current.items()}
            self.assertNotEqual(before,after)
            self.assertEqual(project(election,("synthetic",),after),[])
            second=await g.submit(invoke(other,depends=("gauge.east","gauge.manual"),
                                         preferred_backend="deepseek"))
            self.assertTrue(second.usable)
            self.assertEqual(second.receipt.provider,"deepseek")
            second_event=observed(j,second.id,tuple(current.values()))
            self.assertIsNotNone(second_event)
            self.assertIsNone(observed(j,second.id,tuple(sources.values())))
            gone=await g.inbox.receive(replace(edit,revision=3,phase="deleted",content="Source withdrawn."))
            cold=replay(self.control)
            self.assertEqual(len(snapshot(cold,(*ids,new,gone))),1)
            self.assertEqual(observed(cold,second.id,tuple(current.values())),second_event)
            self.assertEqual(observed(cold,first.id,tuple(sources.values())),event)
            self.assertIsNone(observed(cold,second.id,tuple(sources.values())))
            r=Receipts(cache)
            try:
                with self.assertRaises(Stale):
                    r.acknowledge("synthetic",1,election,"flash",authorized=("synthetic",),
                                  live=after,observed=view)
                d=r.settle("synthetic",1,election)
                self.assertEqual(d,{(("synthetic",),"evidence"):0})
                self.assertEqual(r.settle("synthetic",1,election),d)
                self.assertEqual(r.readers("synthetic",1),("terra",))
            finally:
                r.close()
        self.drive(run,paired_dm=True,policy_version=MIXED,
                   scheduling=Scheduling(image_cognition=True),options=dict(workspace=True),
                   extra=(Provider(companion(6,"synthetic")),))

    def test_provider_capacity_cannot_credit_a_partial_evidence_pair(self):
        from dataclasses import replace
        from native_sources import shown_groups
        async def run(j,tid,g,terra):
            other=Threads(j).open("A second reading")
            def item(n,text):
                return replace(message(tid,n,text),threads=(tid,other))
            a=item(1,"Sensor premise: "+"hello "*414)
            b=item(2,"Manual counterevidence: "+"world "*414)
            ia,ib=await g.inbox.receive(a),await g.inbox.receive(b)
            src=snapshot(j,(ia,ib))
            first_source,second_source=tuple(src.values())
            cards=[dict(id=n,refs=[s.root],scope=["synthetic"],body={"marker":n})
                   for n,s in (("claim",first_source),("counter",second_source))]
            def assemble(name, cs):
                r=tuple((c["refs"][0],src[c["refs"][0]].revision) for c in cs)
                return Unit(name,tuple(c["id"] for c in cs),("synthetic",),r,"evidence",1,
                            payload=fingerprint(cs))
            current={root:s.revision for root,s in src.items()}
            election=select(cards,[assemble("pair",cards)],current,slots=2,byte_cap=1000)
            view=project(election,("synthetic",),current)
            roomy=await g.submit(invoke(tid,body="Assess both observations.",preferred_backend="codex"))
            self.assertTrue(roomy.usable,(roomy.receipt.reason,j.get("unit",roomy.id).data["manifest"]["omitted"]))
            cap=await g.submit(invoke(other,body="Assess available observations. "+"history "*900,
                                      preferred_backend="deepseek"))
            packed=j.get("unit",cap.id,required=True).data
            self.assertIsNotNone(packed["presented"])
            self.assertEqual(packed["manifest"]["shown"],[ia])
            self.assertTrue(any(d["id"]==ib and d["why"]=="capacity"
                                for d in packed["manifest"]["omitted"] if d["kind"]=="delta"))
            self.assertEqual(len(shown_groups(j,roomy.id,view,src)),1)
            self.assertIsNotNone(observed(j,cap.id,(first_source,)))
            from atomic_clip import admissible_prefix
            ordered = tuple(j.get("unit", roomy.id, required=True).data["manifest"]["shown"])
            groups = tuple(tuple(src[root].input_id for root, _ in g["roots"]) for g in view)
            self.assertEqual(admissible_prefix(ordered, len(packed["manifest"]["shown"]), groups), 0)
            self.assertEqual(admissible_prefix(ordered, len(ordered), groups), len(ordered))
            self.assertEqual(shown_groups(j,cap.id,view,src),())
            from native_framing import audit
            layers=dict(workset=[dict(root=first_source.root,revision=first_source.revision,
                                      content="pin")],focus=[],broadcast=view)
            complete=audit(j,roomy.id,layers,src,byte_cap=8192)
            clipped=audit(j,cap.id,layers,src,byte_cap=8192)
            self.assertEqual(complete.prefix,clipped.prefix)
            self.assertTrue(clipped.prefix)
            self.assertEqual(complete.groups,("pair",))
            self.assertEqual(clipped.groups,())
            self.assertNotIn(b"counter",clipped.wire)
            await g.inbox.receive(replace(a,revision=2,phase="deleted",content="gone"))
            self.assertEqual(audit(replay(self.control),roomy.id,layers,src,byte_cap=8192).wire,b"")
            # An independently nominated complete card still proves presentation.
            separate=select(cards,[assemble("only-claim",cards[:1]),assemble("only-counter",cards[1:])],
                            current,slots=2,byte_cap=1000)
            shown=shown_groups(j,cap.id,project(separate,("synthetic",),current),src)
            self.assertEqual([name for name,_ in shown],["only-claim"])
        self.drive(run,paired_dm=True,policy_version=MIXED,
                   scheduling=Scheduling(image_cognition=True,context_bytes=12000),
                   options=dict(workspace=True),extra=(Provider(companion(6,"synthetic")),))

    def test_native_bound_data_changes_two_consumer_outputs_only_with_broadcast(self):
        from dataclasses import replace
        from consumer_probe import compare, recall_links, reconcile
        from native_sources import fixture_cards, shown_groups
        async def run(j,tid,g,terra):
            a=message(tid,1,'{"variable":"height","value":3}')
            b=message(tid,2,'{"variable":"height","value":7}')
            ia,ib=await g.inbox.receive(a),await g.inbox.receive(b)
            source=snapshot(j,(ia,ib))
            cards=fixture_cards(j,source)
            self.assertEqual(len(cards),2)
            live={root:s.revision for root,s in source.items()}
            package=Unit("canonical-pair",tuple(c["id"] for c in cards),("synthetic",),
                         tuple(live.items()),"world",1,payload=fingerprint(cards))
            d=select(cards,[package],live,slots=2,byte_cap=1000)
            call=await g.submit(invoke(tid))
            self.assertTrue(call.usable)
            self.assertEqual([x[0] for x in shown_groups(j,call.id,project(d,["synthetic"],live),source)],
                             ["canonical-pair"])
            off,on,used=compare(reconcile,{},d,["synthetic"],live)
            self.assertEqual(off.state,{})
            self.assertEqual(on.state,{"height":(3,7)})
            self.assertTrue(used)
            _,on,used=compare(recall_links,{},d,["synthetic"],live)
            self.assertTrue(used)
            self.assertEqual(on.state,{"height":tuple(sorted(live.items()))})
            edit=await g.inbox.receive(replace(b,revision=2,phase="edited",content='{"variable":"height","value":3}'))
            changed=snapshot(j,(ia,ib,edit))
            revised={root:s.revision for root,s in changed.items()}
            self.assertEqual(len(fixture_cards(j,source)),1)
            self.assertEqual(project(d,["synthetic"],revised),[])
            newer=fixture_cards(j,changed)
            fresh_pkg=Unit("canonical-pair",tuple(c["id"] for c in newer),("synthetic",),
                           tuple(revised.items()),"world",1,payload=fingerprint(newer))
            new_d=select(newer,[fresh_pkg],revised,slots=2,byte_cap=1000)
            _,on,used=compare(reconcile,{},new_d,["synthetic"],revised)
            self.assertTrue(used)
            self.assertEqual(on.state,{"height":3})
        self.drive(run)
