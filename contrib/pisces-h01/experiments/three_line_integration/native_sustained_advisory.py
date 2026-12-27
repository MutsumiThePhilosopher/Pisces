"""CWM measurements, Care review and a passive NI-5 score in one native owner."""
import asyncio
from dataclasses import replace
from hashlib import sha256
import json
import os
from pathlib import Path
from shlex import quote
import sys
from unittest.mock import patch

from continuity_fixture import AsyncCase
from test_managed_native import bash
from test_multi_reflections import settings
from test_prediction import file, forecast
from test_workspace import continuity

from experiments.care_loop.native_projection import TypedSample, encode_sample
from experiments.cd.native_ae_e import APP, until
from experiments.text_desktop.desktop import Application
from experiments.text_desktop.device_client import Client
from experiments.text_desktop.perception import view
from .test_ni5_shadow import SyntheticFixture, record
from pisces_h01.codec import canonical, hashed, millis
from pisces_h01.continuity import ni5_shadow
from pisces_h01.continuity.care_candidate import CareReview, KIND, SOURCE
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.cwm_observer_producer import SourceMapping
from pisces_h01.continuity.desktop_bridge import DesktopBridge, Permit
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.threads import Threads


class SustainedAdvisory(SyntheticFixture, AsyncCase):
    settings = {"identity_scope": "informed_test"}

    def trial(self):
        published = os.environ.get("PISCES_NI5_FIXED_EXAMPLES")
        if not published:
            trial = ni5_shadow.Trial("synthetic-fixture", "a" * 40, 101, "observed",
                                     self.revisions["observed"], self.query,
                                     sha256(self.query.read_bytes()).hexdigest(), 0, "request")
            return trial, self.path, .7310586

        cases = Path(published).read_bytes()
        self.assertEqual(sha256(cases).hexdigest(), "6004f8f2b71b98841176f476f8b9979d318b9da26ccb71cd756f0d5b104a6f3e")
        scorer = ni5_shadow.SCORER
        release = scorer.with_name("NI5-DIALOGUE-RELEASE.json").read_bytes()
        self.assertEqual(sha256(release).hexdigest(), "20e814b924233ad01ac061196651cd1bbbe2d2cb956192619667c706e9f86eaa")
        case, = [case for case in json.loads(cases)["cases"] if case["fixture"]["corpus"] == "multiwoz"]
        source = json.loads(release)["origins"]["multiwoz"]
        row = json.loads((scorer.parent / "PREREG/NI5-native-preview.json").read_text())["row_index"]
        state = case["states"]["observed"]
        query = self.home / "ni5-query.json"
        query.write_text(canonical(case["query"]), encoding="utf-8")
        trial = ni5_shadow.Trial("multiwoz", source["source_commit"], 101, "observed",
                                 state["state_revision"], query, sha256(query.read_bytes()).hexdigest(),
                                 row, "request")
        return trial, scorer, state["probabilities"][row][ni5_shadow.LABELS.index("request")]

    def exercise(self, enabled, *, revise=False):
        self.clock.t = millis()
        forecast_name = "route.json"
        cwm_source = "synthetic.route-measurement"
        source = self.native.work / self.control.cfg["probe_dir"]
        source.mkdir()
        (source / forecast_name).write_text('{"version": 2, "rule": "east"}', encoding="utf-8")
        reviews = []
        evidence = {"stages": []}
        directions = ("east", "west") if revise else ("east",)

        async def run(journal, thread, gate, provider):
            forecasts = []
            threads = Threads(journal)

            def expect(version):
                with self.open() as runtime:
                    forecasts[:] = [forecast(runtime, file(forecast_name, "field", field=field, equals=value),
                                             horizon=60000) for field, value in (("version", version), ("rule", "east"))]
                current, _ = threads.get(thread)
                threads.revise(thread, current.version, {"evidence": list(forecasts)})
                self.clock.advance(5)

            expect(2)
            sample = TypedSample("fixture-peer", "route-review", "current route", None)
            content = encode_sample(sample)
            observed = Observation(SOURCE, "care.route-review", 1, journal.clock(), content, "synthetic",
                                   coverage="covered", threads=(thread,))
            await gate.inbox.receive(observed)
            support = journal.get("inbox", observed.id, required=True).ref
            goal = "Check the current route before recording it"
            reviews.append(CareReview(thread, sample.subject, sample.scope, goal, (support,),
                                      (hashed(content),), 1.0, journal.clock() + 60_000))
            trial, scorer, expected_score = self.trial()
            advisory = None

            def audit(view):
                for ref in reversed(view.order):
                    event = view.events[ref]
                    if event["kind"] != "runtime.clock":
                        continue
                    facts = view.detail(ref)["facts"].get("ni5_advisory")
                    if facts:
                        return ref, facts

            async def respond(packet, _activity, wire):
                nonlocal advisory
                if packet.envelope["role"] == "recap":
                    return canonical(dict(summary="A route review was recorded.", themes=[], step_ids=[]))
                stage = len(evidence["stages"])
                frame = continuity(wire)
                review, = [card for card in frame.get("image_workspace", ()) if card["kind"] == KIND]
                self.assertEqual(review["body"]["goal"], goal)
                row, = [row for row in frame["deltas"] if row["source"] == cwm_source]
                current = json.loads(row["content"])
                self.assertEqual((current["status"], current["version"]), ("observed_snapshot", stage + 2))
                self.assertIn(row["id"], packet.manifest["shown"])
                self.assertNotIn("ni5_advisory", canonical(frame))
                dynamics = gate.dynamics.read()
                node, = [node for node in dynamics.nodes if node.id == thread]
                self.assertTrue(set(forecasts).intersection(node.prediction_refs))
                evidence["h02"] = journal.get("cursor", gate.dynamics.id, required=True).ref
                if not stage:
                    self.assertTrue(any(delta["source"] == "desktop.sensor" for delta in frame["deltas"]))
                else:
                    self.assertEqual(frame["focus"]["workset"]["material"]["note"], "Reviewed east")
                before = set(journal.items("inbox"))
                signal.touch()

                async def new_screen():
                    for ident, entry in journal.items("inbox").items():
                        current_observation = entry.data["observation"]
                        if ident not in before and current_observation["source"] == "desktop.sensor":
                            event = json.loads(current_observation["content"])
                            if event["kind"] == "screen" and event["window"] == desktop_window:
                                return entry.ref

                evidence["desktop_during_model"] = await until(new_screen)
                if enabled:
                    async with asyncio.timeout(5):
                        while advisory is None:
                            advisory = audit(journal)
                            await asyncio.sleep(.025)
                    ref, score = advisory
                    self.assertEqual((score["status"], score["authority"]), ("scored", None))
                    self.assertAlmostEqual(score["probability"], expected_score, places=6)
                    if not stage:
                        self.assertIn(row["ref"], journal.events[ref]["refs"])
                    else:
                        self.assertNotIn(row["ref"], journal.events[ref]["refs"])
                data = quote(canonical({"direction": current["rule"]}))
                evidence.update(cwm_ref=row["ref"], care_ref=support, provider_request=packet.envelope["request"])
                destination = source / f"reviewed-route-{stage + 1}.json"
                note = quote(canonical({"note": "Reviewed " + current["rule"]}))
                return bash(f"printf %s {note} | continuity keep"
                            f"\nprintf %s {data} > {quote(str(destination.relative_to(self.native.work)))}"
                            "\nFINAL='Recorded the measured route.'")

            async def verify_effect(stretch, ended):
                self.assertEqual(stretch.finish, "local_final")
                job, = stretch.jobs
                action = journal.get("action", job, required=True)
                self.assertEqual((action.data["state"], action.data["attempts"]), ("finished", 1))
                self.assertEqual(action.data["request"], evidence["provider_request"])
                shell, = [row for row in self.native.rows("shell-output") if row.get("run_id") == stretch.run]
                self.clock.advance(5)
                destination = f"reviewed-route-{ended}.json"
                desired = directions[ended - 1]
                with self.open() as runtime:
                    readback = runtime.probe(destination, "direction", refs=(shell["step_id"],))
                    outcomes = [runtime.db.execute("SELECT status FROM decisions WHERE prediction=?", (ref,))
                                .fetchone()["status"] for ref in forecasts]
                self.assertEqual(outcomes, ["verified", "verified" if ended == 1 else "contradicted"])
                self.assertEqual(json.loads((source / destination).read_text()), {"direction": desired})
                _, work = threads.get(thread)
                self.assertEqual(work.data["material"]["note"], f"Reviewed {desired}")
                evidence["stages"].append(dict(action=action.ref, readback=readback, direction=desired,
                                                forecasts=list(forecasts), outcomes=outcomes,
                                                care_ref=evidence["care_ref"], cwm_ref=evidence["cwm_ref"],
                                                desktop=evidence["desktop_during_model"], workset=work.ref,
                                                h02=evidence["h02"]))
                if ended < len(directions):
                    (source / forecast_name).write_text('{"version": 3, "rule": "west"}', encoding="utf-8")
                    self.clock.advance(300)
                    expect(3)

            provider.respond = respond
            desktop = self.home / "desktop"
            desktop.mkdir()
            signal, receipt = desktop / "repaint", desktop / "receipt"
            app = Application("route-view", (sys.executable, "-u", "-c", APP, str(signal), str(receipt)))
            with patch.object(ni5_shadow, "SCORER", scorer):
                async with Client(desktop, [app]) as device:
                    desktop_window = await asyncio.to_thread(device.open, "route-view")

                    async def ready():
                        state = await asyncio.to_thread(device.observe)
                        return "Fixture ready" in str(state["screen"]["rows"])

                    await until(ready)
                    bridge = DesktopBridge(gate, device, Permit(gate.grant.id, thread, ("route-view",)),
                                           guard=lambda: True, projector=view)
                    self.assertTrue(await bridge.sample())
                    async with Host(gate, self.native, desktop_bridge=bridge) as host:
                        owner = Cognition(host, displayed=verify_effect, ni5_trial=trial if enabled else None)
                        owner.cwm_observer_mapping = SourceMapping(cwm_source, "route", forecast_name, "synthetic",
                                                                   thread, "route.measurement")
                        status = await owner.run()
            self.assertEqual((status["phase"], status["ended"], status["failures"]),
                             ("rounds", len(directions), []))
            self.assertEqual(sum(packet.envelope["role"] == "monolith" for packet, _ in provider.calls),
                             len(directions))
            self.assertFalse(gate.ledger.pending())
            self.assertEqual(len(journal.items("action")), len(directions))
            cold = replay(self.control)
            self.assertEqual(cold.checksum(), journal.checksum())
            self.assertEqual(audit(cold), advisory)
            if advisory:
                _, score = advisory
                self.assertEqual(
                    (score["corpus"], score["source_commit"], score["seed"], score["view"],
                     score["state_revision"], score["query_sha256"], score["row"], score["label"]),
                    (trial.corpus, trial.source_commit, trial.seed, trial.view,
                     trial.state_revision, trial.query_sha256, trial.row, trial.label),
                )
            evidence.update(score_ref=advisory[0] if advisory else None,
                            score=advisory[1] if advisory else None, corpus=trial.corpus, replay=journal.checksum())

        options = settings()
        options["options"].update(care_reviews=lambda: tuple(reviews))
        options["scheduling"] = replace(options["scheduling"], h02_dynamics=True, workspace_tokens=6400,
                                         exploration=False, listen_when_idle=True, projection_ms=250)
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"

        def monotonic():
            return self.clock() / 1000

        self.drive(run, rounds=len(directions), duration=600_000, rest_ms=0,
                   journal=Journal(self.control, clock=self.clock, monotonic=monotonic),
                   clock={"now": self.clock, "monotonic": monotonic}, **options)
        record("sustained-advisory", enabled=enabled, **evidence)

    def test_shadow_score_has_no_decision_or_effect_authority(self):
        self.exercise(True)

    def test_shadow_disabled_has_same_native_effect(self):
        self.exercise(False)

    def test_source_revision_changes_the_next_effect_with_passive_shadow_enabled(self):
        self.exercise(True, revise=True)
