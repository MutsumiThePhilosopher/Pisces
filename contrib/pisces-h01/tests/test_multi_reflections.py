"""Synthetic only: real one-board nomination and activation, no model network."""
from unittest.mock import patch
from continuity_fixture import AsyncCase, invoke, message
from pisces_h01.continuity.threads import Threads
from pisces_h01.continuity.journal import replay
from test_background_recovery import setup, seal
from test_common_intention import opts
from test_workspace import continuity
from pisces_h01.continuity.scheduler import Scheduling


def receipt_settings():
    return dict(calls=10,receive=1024,
                scheduling=Scheduling(image_cognition=True,image_recall=False),
                options=dict(workspace=True,multi_reflections=True))


def settings():
    config=opts()
    config["options"]["multi_reflections"]=True
    return config


def two(j,t):
    a,b=setup(j,t)
    ts=Threads(j)
    other=ts.open("Second hypothesis")
    refs=[ts.get(x)[1].ref for x in (a,b)]
    ts.revise(other,1,{"impression":dict(cue="tide",statement="A distinct interpretation is pending.",
        assessment="tentative",supports=refs,challenges=[])},impression_refs=refs)
    ts.transition(other,ts.get(other)[0].version,"dormant","quiet")
    return a,b,other


class MultipleReflection(AsyncCase):
    configuration = staticmethod(receipt_settings)

    def test_empty_and_two_nominees_single_actual_election(self):
        async def run(j,t,g,p):
            ts=Threads(j)
            ts.transition(t,1,"dormant","quiet")
            self.assertEqual(g.image_cognition.idle_candidates(),())
            self.assertIsNone(g.image_cognition.idle())
            self.assertFalse(p.calls)
            # Setup a new thread with exact current historical supports.
            t=ts.open("First hypothesis")
            a,b,other=two(j,t)
            candidates=g.image_cognition.idle_candidates()
            self.assertEqual({x[-1].thread for x in candidates},{t,other})
            board=g.compiler.workspace
            cap=1
            def collect(*_): return [],"normal",cap,8000,[],0
            with patch.object(board,"_collect",side_effect=collect):
                fresh=message(a,44,"Competing observation")
                await g.inbox.receive(fresh)
                await board.update()
                event=j.detail(j.get("cursor","board").ref)
                ranked=event["facts"]["ranked"]
                self.assertEqual(len([r for r in ranked if r["kind"]=="common_reflection"]),2)
                self.assertIsNone(g.image_cognition.idle())
                self.assertFalse(p.calls)
                cap=8
                await board.update()
                selected=j.get("cursor","board").data["selected"]
                elected=next(j.get("workspace",ident).data["content"]["target"] for ident in selected
                         if j.get("workspace",ident).data["content"]["kind"]=="common_reflection")
                self.assertEqual(g.image_cognition.idle(),elected)
                loser=other if elected==t else t
                self.assertEqual(ts.get(loser)[0].data["state"],"dormant")
                outcome=await g.submit(invoke(elected,preferred_backend="codex"))
                self.assertTrue(outcome.usable)
                pkt,wire=p.calls[-1]
                self.assertEqual(len([c for c in continuity(wire)["image_workspace"] if c["kind"]=="reflect"]),1)
                self.assertEqual(pkt.manifest["background_plan"]["sources"],
                                 g.image_cognition._idle_state()[1]["active"]["refs"])
                s=seal(j,elected,"closed")
                g.image_cognition.settle_idle(elected,j.get("service",s).ref,interrupted=False,
                                              modified=False,completed=True)
                self.assertIn(loser,{x[-1].thread for x in g.image_cognition.idle_candidates()})
                self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,**self.configuration())

    def test_revised_source_invalidates_unactivated_nominees(self):
        async def run(j,t,g,p):
            a,b,other=two(j,t)
            board=g.compiler.workspace
            with patch.object(board,"_collect",return_value=([],"normal",8,8000,[],0)):
                await board.update()
                self.assertEqual(len(g.image_cognition.idle_candidates()),2)
                ts=Threads(j)
                ts.revise(a,ts.get(a)[0].version,{"note":"Corrected source"})
                self.assertEqual(g.image_cognition.idle_candidates(),())
                self.assertIsNone(g.image_cognition.idle())
                self.assertFalse(p.calls)
                self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(run,**self.configuration())


class CommonMultipleReflection(MultipleReflection):
    configuration = staticmethod(settings)
