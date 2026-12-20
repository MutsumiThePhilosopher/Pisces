"""One synthetic timeline through H01, with observation and correction controls."""
import asyncio
import json
from dataclasses import replace
from types import SimpleNamespace

from continuity_fixture import AsyncCase, Provider, invoke, message
from experiments.image_dual_preflight import pair_receipts
from pisces_h01.codec import Rejected, canonical
from pisces_h01.continuity.actions import Broker
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.journal import change, replay, uuid4
from pisces_h01.continuity.ledger import bound_receipt
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.peer_relay import ticket
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
import test_image_world_feedback
from test_prediction import file, forecast, result
from test_workspace import continuity


class CognitionJourney(AsyncCase):
    setup_run = test_image_world_feedback.WorldFeedback.setup_run

    def journey(self, reading, *, correct=False):
        journal = self.setup_run()
        cue = "journey-gauge.json"
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        marker = cue
        target = area / marker
        flash = Provider(Backend("deepseek", "deepseek-flash", "text", 19,
                                 ("synthetic",), max_output=1024))

        async def run(j, initial, g, codex):
            ts = Threads(j)
            ts.transition(initial, 1, "dormant", "unrelated")
            source = ts.open(cue, delta={"note": cue + ": tide moves east."})
            source_ref = ts.get(source)[1].ref
            support = ts.open(cue, delta={"note": cue + ": second supporting sample."})
            support_ref = ts.get(support)[1].ref
            producer = ts.open(cue)
            consumer = ts.open(cue + " independent probe")
            ts.revise(producer, 1, {
                "continuations": ["Compare the next tide observation."],
                "impression": dict(cue=cue, statement="Prior readings suggest an east tide.",
                                   assessment="tentative", supports=[source_ref, support_ref],
                                   challenges=[])}, impression_refs=[source_ref, support_ref])
            seeded = await g.submit(replace(invoke(producer), preferred_backend="deepseek"))
            self.assertTrue(seeded.usable)
            for tid in (source, support, producer, consumer):
                ts.transition(tid, ts.get(tid)[0].version, "dormant", "waiting")
            g.peer_relay.subscribe(producer, consumer)

            with self.open() as r:
                pid = forecast(r, file(marker, "field", field="choice", equals="east"),
                               .99, horizon=1000)

            begun, resume = asyncio.Event(), asyncio.Event()
            async def backend(pkt, activity, request):
                if pkt.manifest.get("background_plan"):
                    begun.set()
                    await resume.wait()
                    return bound_receipt(pkt, "cancelled", activity=uuid4(), usage=None)
                return "Synthetic provider acknowledged"
            codex.respond = flash.respond = backend

            async with Host(g, self.native) as native:
                cog = Cognition(native)
                native.authorize = cog.authorize
                await cog.opportunity()
                try:
                    await asyncio.wait_for(begun.wait(), 10)
                    elsewhere = message(initial, 1, "Unrelated observation")
                    await g.inbox.receive(elsewhere)
                    await cog.route(elsewhere.id, j.get("inbox", elsewhere.id, required=True))
                    self.assertFalse(codex.interrupts or flash.interrupts)
                    with self.open() as r:
                        if reading is not None:
                            self.clock.advance(100)
                            target.write_text(canonical(dict(choice=reading)))
                            observation = r.probe(marker, "choice")
                        else:
                            self.clock.advance(1100)
                            r.tick()
                            observation = None
                        verdict = result(r, pid)
                    expected = {"east": "verified", "west": "contradicted",
                                None: "expired_unobserved"}[reading]
                    self.assertEqual(verdict["status"], expected)
                    if observation:
                        self.assertEqual(verdict["evidence"], [observation])
                    else:
                        self.assertIsNone(verdict["brier"])
                    new = message(producer, 2, "Gauge cycle completed; check the evidence.")
                    await g.inbox.receive(new)
                    inbox = j.get("inbox", new.id, required=True)
                    await cog.route(new.id, inbox)
                    await cog.route(new.id, inbox)
                    self.assertEqual(len(codex.interrupts + flash.interrupts), 1)
                finally:
                    resume.set()
                stretch = await cog.foreground
                self.assertEqual(stretch.finish, "yield")
                self.assertFalse(stretch.jobs)
                await cog.finish()
            self.assertEqual([d.thread for d in g.image_cognition._idle_state()[2].deferred],
                             [producer])

            displayed, latest = set(), []
            kind = {"east": "prediction_confirmation", "west": "prediction_error",
                    None: "coverage_gap"}[reading]
            choice = {"prediction_confirmation": "secondary", "prediction_error": "crosscheck",
                      "coverage_gap": "coverage_scan"}
            async def gather(pkt, activity, request):
                state = continuity(request)
                self.assertNotIn(pid, canonical(state.get("broadcast", [])))
                cards = state.get("image_workspace", [])
                displayed.update(c["kind"] for c in cards)
                latest[:] = [c for c in cards if c["body"].get("prediction") == pid]
                return canonical(dict(probe=choice[latest[0]["kind"]])) if latest else "wait"
            flash.respond = codex.respond = gather

            # Pressure stays on while the thread earns a presentation for
            # non-sensor lanes. Each call goes through signed admission.
            effects = []
            for step in range(8):
                for n in range(4):
                    await g.inbox.receive(message(producer, 100+4*step+n,
                                                  f"{cue}: new instrument packet {step}:{n}"))
                out = await g.submit(replace(invoke(producer, body="Choose the next gauge probe."),
                                             preferred_backend="deepseek"))
                self.assertTrue(out.usable)
                if latest:
                    self.assertEqual(len(latest), 1)
                    self.assertEqual(latest[0]["kind"], kind)
                    packet = flash.calls[-1][0]
                    ref, = latest[0]["refs"]
                    item, = [c for x in packet.manifest["included"]
                             for c in x.get("native_cards", []) if c["ref"] == ref]
                    self.assertIn(ref, packet.manifest["refs"])
                    presentation = j.get("access", "board." + producer + "." + item["id"])
                    self.assertEqual((presentation.data["ref"], presentation.data["request"]),
                                     (ref, out.id))
                    if observation:
                        self.assertIn(observation, canonical(latest[0]))
                    effects.append((out, json.loads(out.receipt.response)["probe"]))
            self.assertIn("observation", displayed)
            self.assertTrue(displayed & {"recall", "continuation"}, displayed)
            self.assertEqual(len(effects), 1, (displayed, [(x.data["content"]["kind"], x.data["content"]["target"]) for x in j.items("workspace").values()]))
            verified, next_probe = effects[0]
            self.assertEqual(next_probe, choice[kind])

            # Preserve the completed reading decision, then require the
            # relay's additional calibration source to be actually shown.
            ts.revise(producer, ts.get(producer)[0].version,
                      {"continuations": ["Evidence-backed probe: " + next_probe]},
                      unit=verified.id)
            calibration = ts.open(cue, delta={"note": cue + " independent calibration for " + next_probe})
            calibration_ref = ts.get(calibration)[1].ref
            ts.transition(calibration, 1, "dormant", "calibration recorded")
            async def compose(pkt, activity, request):
                return canonical(dict(recommend=next_probe, source=calibration_ref)) if any(
                    calibration_ref in item.get("recalls", {}) for item in pkt.manifest["included"]
                ) else "wait"
            flash.respond = compose
            for _ in range(8):
                composed = await g.submit(replace(invoke(producer, body="Review the calibration."),
                                                    preferred_backend="deepseek"))
                self.assertTrue(composed.usable)
                if composed.receipt.response != "wait":
                    break
            self.assertEqual(json.loads(composed.receipt.response)["recommend"], next_probe)

            # Model recommendation -> synthetic bound receipt -> versioned
            # impression -> native scheduler dispatch to the other provider.
            # No physical probe is executed by the provider.
            receipt = await Broker(g, self.native).record(uuid4(), "finished",
                        request=composed.id, thread=producer, epoch=j.epoch, grant=j.grant, rc=0)
            version = ts.get(producer)[0].version
            handoff = ts.revise(producer, version, dict(
                impression=dict(cue=cue, statement="Recommend " + next_probe,
                                assessment="revised", supports=[source_ref, support_ref], challenges=[calibration_ref]),
                status="dormant", reason="waiting for independent review"),
                unit=composed.id, receipts=[receipt])
            # Finish association consumers, then leave only this peer pair
            # eligible for the last step of the fixture. The earlier gauge
            # traffic and admitted workspace cards remain in the journal.
            await asyncio.gather(*g.compiler.workspace.tasks.values())
            for tid in (initial, source, support, calibration, consumer):
                thread = ts.get(tid)[0]
                if thread.data["state"] == "runnable":
                    ts.transition(tid, thread.version, "dormant", "end of fixture work")

            reviewed = []
            async def reviewer(pkt, activity, request):
                cards = continuity(request)["image_workspace"]
                peer, = [c for c in cards if c["body"].get("peer")]
                self.assertEqual(peer["refs"], [handoff])
                self.assertEqual(peer["body"]["statement"], "Recommend " + next_probe)
                if correct:
                    ts.revise(source, ts.get(source)[0].version,
                              {"note": "The earlier calibration was withdrawn."})
                return "Independently received " + next_probe
            codex.respond = reviewer
            async def step(tid):
                out = await g.submit(invoke(tid))
                reviewed.append(out)
                service = uuid4()
                j.emit("runtime.clock", [change("service", service, None,
                       dict(owner=j.epoch, thread=tid, state="local_final"))],
                       [ts.get(tid)[1].ref])
                return SimpleNamespace(id=service, finish="local_final", units=[out.id])
            scheduler = Cognition(SimpleNamespace(g=g, authorize=None, step=step, wake=asyncio.Event()))
            await scheduler.opportunity()
            self.assertIsNotNone(scheduler.foreground)
            await scheduler.foreground
            self.assertEqual(scheduler.current[0], consumer)
            await scheduler.finish()
            decision, = reviewed
            self.assertEqual(decision.receipt.provider, "codex")
            self.assertEqual(decision.usable, not correct)
            self.assertEqual(ticket(j, consumer).data["state"], "stale" if correct else "settled")
            # Certify actual signed provenance, not two API names in a log.
            proof = pair_receipts(j, composed.id, decision.id)
            self.assertEqual(proof["provider_authenticity"], "unverified")
            self.assertEqual(proof["settlement"], "stale" if correct else "settled")
            self.assertEqual([u["provider"] for u in proof["units"]], ["deepseek", "codex"])
            with self.assertRaisesRegex(Rejected, "pair_signed_source"):
                pair_receipts(j, decision.id, composed.id)
            with self.assertRaisesRegex(Rejected, "pair_causal_source"):
                pair_receipts(j, verified.id, decision.id)

            self.assertFalse(j.items("reply"))
            self.assertTrue(all(a.data["thread"] == producer for a in j.items("action").values()))
            self.assertEqual(replay(self.control).checksum(), j.checksum())

        self.drive(run, extra=(flash,), journal=journal, calls=24, rounds=3, receive=1024,
                   options=dict(workspace=True),
                   scheduling=Scheduling(image_cognition=True))

    def test_confirmed_forecast_continues_to_secondary_probe(self):
        self.journey("east")

    def test_counterevidence_routes_to_crosscheck_and_stale_peer_is_fenced(self):
        self.journey("west", correct=True)

    def test_missing_reading_requests_coverage_without_claiming_error(self):
        self.journey(None)
