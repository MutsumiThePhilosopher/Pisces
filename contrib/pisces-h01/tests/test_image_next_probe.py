"""Matched, side-effect-free choice of next observation through H01."""
import asyncio
import json

from continuity_fixture import AsyncCase, invoke
from pisces_h01.codec import canonical
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
import test_image_world_feedback as fixture
from test_prediction import event, file, forecast, result
from test_workspace import continuity


ASK="Read the working set and propose only the initial east route forecast."
FOLLOW="Given the previous forecast and its evidence, choose the next read-only probe."
TARGET="synthetic-gauge.json"
SENSORS={"secondary","crosscheck","coverage_scan"}


class NextProbe(AsyncCase):
    def arm(self, observation):
        case=fixture.WorldFeedback()
        case.setUp()
        try:
            journal=case.setup_run()
            area=case.native.work/case.control.cfg["probe_dir"]
            area.mkdir()
            target=area/TARGET
            chosen=[]

            async def scenario(j,t,g,p):
                async def peer(packet,active,request):
                    task=request["messages"][0]["content"]
                    if task==ASK:
                        return canonical(dict(expected="east",probability=.99))
                    self.assertEqual(task,FOLLOW)
                    cards=continuity(request)["image_workspace"]
                    evidence=[c for c in cards if c["kind"] in (
                        "prediction_confirmation","prediction_error","coverage_gap")]
                    self.assertEqual(len(evidence),1,cards)
                    card,=evidence
                    paths={"prediction_confirmation":"secondary",
                           "prediction_error":"crosscheck","coverage_gap":"coverage_scan"}
                    return canonical(dict(probe=paths[card["kind"]],receipt=card["body"]["source_refs"][0]))

                p.respond=peer
                thread=Threads(j).open("Synthetic gauge routing")
                first=await g.submit(invoke(thread,body=ASK))
                self.assertTrue(first.usable)
                vote=json.loads(first.receipt.response)
                self.assertEqual(vote,dict(expected="east",probability=.99))
                proposal=dict(target=file(TARGET,"field",field="choice",equals=vote["expected"]),
                              outcomes=["yes","no"],probabilities=[vote["probability"],.01],
                              horizon_ms=1000)
                origin=j.get("unit",first.id,required=True)
                self.assertEqual(origin.data["state"],"completed")
                with case.open() as r:
                    pid=r.propose("register",proposal)
                j.emit("workspace.proposed",refs=[origin.ref,pid],
                       facts=dict(kind="fixture_forecast",forecast=pid))
                with case.open() as r:
                    self.assertFalse(target.exists())
                    case.clock.advance(100)
                    if observation:
                        target.write_text(canonical(dict(choice=observation)))
                        obs=r.probe(TARGET,"choice")
                    else:
                        obs=None
                        case.clock.advance(1100)
                        r.tick()
                    settled=result(r,pid)
                    expected={"east":"verified","west":"contradicted",None:"expired_unobserved"}
                    self.assertEqual(settled["status"],expected[observation])
                    if obs:
                        self.assertEqual(settled["evidence"],[obs])
                    else:
                        self.assertIsNone(settled["brier"])

                # Same current input and provider across arms, fresh thread.
                reader=Threads(j).open("Synthetic gauge routing")
                second=await g.submit(invoke(reader,body=FOLLOW))
                self.assertTrue(second.usable)
                vote=json.loads(second.receipt.response)
                self.assertIn(vote["probe"],SENSORS)
                frame=continuity(p.calls[-1][1])
                candidates=[c for c in frame["image_workspace"] if c["body"].get("prediction")==pid]
                self.assertEqual(len(candidates),1,candidates)
                self.assertIn(vote["receipt"],candidates[0]["body"]["source_refs"])
                self.assertFalse(j.items("action"))
                self.assertFalse(j.items("reply"))
                chosen.append(vote["probe"])

            case.drive(scenario,journal=journal,options=dict(workspace=True),
                       scheduling=Scheduling(background=1,image_cognition=True))
            choice,=chosen
            return choice
        finally:
            case.doCleanups()

    def test_prediction_result_changes_next_probe_without_model_writing_observation(self):
        self.assertEqual([self.arm(x) for x in ("east","west",None)],
                         ["secondary","crosscheck","coverage_scan"])


    def test_unrelated_early_event_does_not_withdraw_confirmation(self):
        self.check_other_instance()

    def test_confirmation_with_digit_groups_in_native_observation_id(self):
        self.check_other_instance("cdefabcd-1234-4321-8987-eeeeffffeeee")

    def check_other_instance(self, observation_id=None):
        case=fixture.WorldFeedback()
        case.setUp()
        try:
            journal=case.setup_run()
            # Instance is an authored forecast argument. Keep it independent
            # of the generated observation ID under test.
            instance="cdefabcd-abcd-4abc-8def-eeeeffffeeee"
            marker="synthetic-gauge"
            with case.open() as r:
                began=case.clock()
                pid=forecast(r,event(marker,value="east",instance=instance),.99,horizon=1000)
                case.clock.advance(25)
                if observation_id is None:
                    r.signal("result",marker,"east",instance=instance)
                else:
                    ref=r.record("observation.recorded","observer",dict(
                        matcher="event/v1",object=marker,covered=True,
                        detail=dict(topic="result",value="east",instance=instance)),
                        eid=observation_id)
                    self.assertEqual(ref,observation_id)
                    self.assertIn(ref,result(r,pid)["evidence"])
                self.assertEqual(result(r,pid)["status"],"verified")

            async def run(j,t,g,p):
                tid=Threads(j).open(marker)
                # Admission order is not the property under test. If a
                # separate world card gets the first seat, wait for this
                # forecast's own signed presentation before editing history.
                for _ in range(5):
                    out=await g.submit(invoke(tid,body=FOLLOW))
                    self.assertTrue(out.usable)
                    packet,req=p.calls[-1]
                    if any(c["kind"]=="prediction_confirmation" and c["body"]["prediction"]==pid
                           for c in continuity(req)["image_workspace"]):
                        break
                else:
                    self.fail("confirmation not presented within the fixture budget")
                self.assertTrue(any(k.startswith("revision.") for k in packet.envelope["readset"]))
                with case.open() as r:
                    # Late arrival, but this observation belongs to a different instance.
                    r.signal("result",marker,"west",occurred_at=began-1,
                             instance="cdefabcd-abcd-4abc-8def-eeeeffffeeef")
                    state=result(r,pid)["status"]
                # The matcher above is instance-specific; another event must not
                # disturb this prediction, even if it would otherwise be early.
                self.assertEqual(state,"verified")
                await asyncio.to_thread(g.compiler.workspace.recheck,packet.envelope["readset"])
                self.assertTrue(g.valid(packet.envelope))
            case.drive(run,journal=journal,options=dict(workspace=True),
                       scheduling=Scheduling(background=3,image_cognition=True))
        finally:
            case.doCleanups()
