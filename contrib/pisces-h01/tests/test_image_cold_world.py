"""A closed native transcript must not erase still-elected world cards."""
import json
from continuity_fixture import AsyncCase, invoke
from deep_fixture import HTTP, chat, profile
from pisces_h01.codec import canonical
from pisces_h01.continuity.policy import window
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
import test_image_world_feedback as fixture
from test_prediction import event, forecast, result
from test_image_provider_wire import image_view

class ColdWorld(AsyncCase):
    setup_run=fixture.WorldFeedback.setup_run

    def test_currently_elected_belief_survives_cold_request(self):
        self.exercise_current(True)

    def test_narrow_elected_confirmation_survives_cold_request(self):
        self.exercise_current(False)

    def exercise_current(self,wide):
        j=self.setup_run()
        with self.open() as r:
            pid=forecast(r,event("synthetic-lagoon",value="east"),.95,horizon=1500)
            self.clock.advance(20)
            r.signal("result","synthetic-lagoon","east")
            self.assertEqual(result(r,pid)["status"],"verified")
        p=profile(mode="tools",calls=4,buffer_seconds=450)
        if wide:
            p=window(p)
        async def run(j,t,g,_):
            http=HTTP([chat("One."),chat("Two.")])
            deep=g.providers["deepseek"]=DeepSeek(p,http)
            thread=Threads(j).open("synthetic-lagoon")
            iv=invoke(thread,body="Read the measurement.")
            first=await g.submit(iv)
            self.assertTrue(first.usable)
            kind="belief" if wide else "prediction_confirmation"
            visible=lambda w: any(c["kind"]==kind and "synthetic-lagoon" in canonical(c["body"]) for c in
                                  image_view(json.loads(w["messages"][-1]["content"])))
            self.assertTrue(visible(http.calls[0]),image_view(json.loads(http.calls[0]["messages"][-1]["content"])))
            deep.drop(j.get("unit",first.id,required=True).data["session"],reason="expired")
            second=await g.submit(iv)
            self.assertTrue(second.usable)
            current=g.compiler.workspace.visible(thread,p,current=True)
            self.assertTrue(any(x.data["content"]["kind"]==kind and "synthetic-lagoon" in canonical(x.data["content"]["data"]) for _,x in current))
            self.assertTrue(visible(http.calls[1]),"same elected world fact was lost after cold rebuild")
            outer=json.loads(http.calls[1]["messages"][-1]["content"])
            data=json.loads(outer["input"][-1]["content"].split("\n",1)[1])
            self.assertFalse(any(x["value"]["kind"]==kind for x in data["broadcast"]))
            receipt=second.receipt.wire()["protocol"]
            self.assertEqual(receipt["input_kind"],"cold")
            if wide:
                self.assertEqual(receipt["prefix"]["reused_messages"],0)
            else:
                self.assertEqual(receipt["manifest"]["assistants"],0)
            self.assertEqual(len(http.calls),2)
            self.assertFalse(j.items("action") or g.ledger.pending())
        cfg=Scheduling(image_cognition=True)
        self.drive(run,journal=j,profile=p,calls=4,receive=10000,
                   scheduling=cfg.window() if wide else cfg,options=dict(workspace=True))

    def test_old_world_row_is_not_replayed_after_measurement_changes(self):
        self.exercise_revision(True)

    def test_narrow_world_row_is_not_replayed_after_measurement_changes(self):
        self.exercise_revision(False)

    def exercise_revision(self,wide):
        j=self.setup_run()
        area=self.native.work/self.control.cfg["probe_dir"]
        area.mkdir()
        target=area/"lamp.json"
        target.write_text(canonical(dict(choice="magenta")))
        with self.open() as r:
            r.probe("lamp.json","choice")
        p=profile(mode="tools",calls=4,buffer_seconds=450)
        if wide:
            p=window(p)

        async def run(j,t,g,_):
            http=HTTP([chat("One."),chat("Two.")])
            g.providers["deepseek"]=DeepSeek(p,http)
            tid=Threads(j).open("lamp.json")
            iv=invoke(tid,body="Read the status.")
            first=await g.submit(iv)
            self.assertTrue(first.usable)
            original=canonical(http.calls[0])
            self.assertIn("magenta",original)
            await g.compiler.workspace.update()
            target.write_text(canonical(dict(choice="cyan")))
            with self.open() as r:
                self.clock.advance(10)
                r.probe("lamp.json","choice")
            second=await g.submit(iv)
            self.assertTrue(second.usable)
            current=canonical(http.calls[1])
            self.assertIn("cyan",current)
            self.assertNotIn("magenta",current)
            self.assertEqual(second.receipt.wire()["protocol"]["rollover"],"world_source_revised")
            self.assertEqual(len(http.calls),2)
        cfg=Scheduling(image_cognition=True)
        self.drive(run,journal=j,profile=p,calls=4,receive=10000,
                   scheduling=cfg.window() if wide else cfg,options=dict(workspace=True))
