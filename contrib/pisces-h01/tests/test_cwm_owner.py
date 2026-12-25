"""Private-shaped paired Host, temporary identity, inert ports and local H01."""
import asyncio
from contextlib import ExitStack
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import test_joined_owner
from continuity_fixture import AsyncCase, invoke
from test_prediction import file, forecast, spec
from test_world import atom, define

from pisces_h01 import budget, events, experience, runtime
from pisces_h01.codec import Rejected, canonical, hashed, millis
from pisces_h01.continuity import cognitive_view
from pisces_h01.continuity.actions import Job
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.cwm_selected_stage_forecast import match
from pisces_h01.continuity.gateway import Pending
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.ledger import bound_receipt
from pisces_h01.continuity.scheduler import Ready
from pisces_h01.continuity.stage import Stage, stamp
from pisces_h01.continuity.cwm_scope import OBSERVER, REPORT
from pisces_h01.continuity.journal import change, replay, uuid4
from pisces_h01.continuity.providers.increment import read
from pisces_h01.continuity.sessions import session_key
from pisces_h01.continuity.threads import Threads
from pisces_h01.store import state_digest


class PairedSources(AsyncCase):
    open_owner = test_joined_owner.JoinedOwner.open_owner

    def attach_owner(self):
        self.tenure = self.enterContext(ExitStack())
        with patch.object(self, "enterContext", self.tenure.enter_context):
            self.g = g = self.open_owner()
        self.j = j = g.j
        self.now = max(getattr(self, "now", 0) + 50, g.controls.now() + 100)
        j.clock = lambda: self.now
        self.threads = Threads(j)
        self.host = g.mirror.__self__
        self.loop = Cognition(self.host, direct=SimpleNamespace(host=self.host))

    def setUp(self):
        test_joined_owner.JoinedOwner.setUp(self)
        self.attach_owner()
        self.tid = self.threads.open()
        self.runner = self.enterContext(asyncio.Runner())
        self.focus(self.tid)
        folder = self.control.work / self.control.cfg["probe_dir"]
        folder.mkdir(exist_ok=True)
        self.path = folder / "reading.json"
        self.path.write_text('{"version": 1, "rule": "local"}')

    def focus(self, thread):
        j = self.j
        v = dict(schema="pisces.period/2", epoch=j.epoch, subject=thread, state="admitted",
                 flash_exploration=self.tid)
        j.emit("focus.arbitration", [change("runtime", j.grant, j.get("runtime", j.grant), v)],
               [self.threads.get(thread)[0].ref])

    def session(self):
        return runtime.session(self.control, now=self.j.clock)

    def cite(self, *refs):
        t = self.threads.get(self.tid)[0]
        return self.threads.revise(self.tid, t.version, dict(note="Check readings", evidence=list(refs)))

    def predict(self):
        with self.session() as r:
            return [forecast(r, file(self.path.name, test="field", field=k, equals=v), horizon=10000)
                    for k, v in (("version", 1), ("rule", "other"))]

    def project(self):
        self.now += 10
        self.runner.run(self.loop.project())
        self.runner.run(self.g.compiler.workspace.drain())
        self.g.compiler.workspace.refresh(reader=self.tid)

    def packet(self, *, thread=None):
        g = self.g
        inv = invoke(thread or self.tid)
        choice = None if self.j.get("session", session_key(inv.thread, inv.role)) else "codex"
        binding = g.sessions.bind(inv, owner_choice=choice)
        profile = g.grant.backends[binding["provider"]]
        frame = g.image_cognition.frame(inv, profile)
        shared = cognitive_view.project(self.j, g.grant, inv, profile, g.compiler.workspace, frame=frame)
        packet, rows = g.compiler.compile(inv, binding, uuid4(), g.ledger.remaining(),
                                          image_frame=frame, shared_view=shared)
        data = read(packet.validate(profile)["messages"][-1])
        return packet, data, rows

    def complete(self, packet, rows, code="true"):
        g = self.g
        e = packet.envelope
        plan = g.arbiter.decide([Ready(self.tid)])
        g.ledger.reserve(packet, plan, g.arbiter.commit(plan))
        g.ledger.start(packet, rows, g.inbox, e["payload_hash"])
        receipt = bound_receipt(packet, "completed", effective=e["effort"], activity=uuid4(),
                                response="Offline", usage=dict(in_tok=150, out_tok=20, cached=80, uncached=70),
                                remote_end=True, harness_end=True)
        g.arbiter.settle(self.tid, 175)
        unit = g.ledger.settle(receipt, 175, g.arbiter.snapshot()).data
        self.assertTrue(g.valid(unit))
        run = self.native.append("shellm-run", source="monolith")
        ident = self.runner.run(self.host.broker.propose(e["request"], run, code))
        return Job(self.host.broker, ident, unit, run, None)

    def test_job_history_review_keeps_only_already_returned_native_ids(self):
        self.native.append("thought", source="monolith", content="Historical coastal view")
        old = self.native.rows("thought")[-1]["step_id"]
        self.project()
        packet, _, rows = self.packet()
        job = self.complete(packet, rows)
        req = dict(type="job", op="experience", data=dict(kind="native", source="trajectory", query="coastal"))
        result = self.runner.run(job.job_tool(req))
        self.assertEqual([x["step"] for x in result["records"]], [old])
        summary = result["history_review"]
        self.assertEqual(summary["references"], [old])
        self.assertEqual(summary["skill"], "unknown")
        self.assertNotIn("coastal", str(summary))
        self.assertFalse(job.recalled_experiences)
        self.g.controls.stop("pause")
        with self.assertRaises(Rejected):
            self.runner.run(job.job_tool(req))

    def worker(self, code):
        self.now = millis()
        broker = self.host.broker
        if broker.n is None:
            budget.create(self.control.directory, "offline-h01", max_calls=8, max_output=512, max_seconds=300)
            broker.n = self.native
        self.project()
        packet, _, rows = self.packet()
        job = self.complete(packet, rows, code)
        directory = self.native.home / "tmp" / ("shellm-run." + job.run)
        directory.mkdir()
        result = self.runner.run(broker.execute(job.id, job.run, code, directory, "set +x\n"+code+"\nset +x\n"))
        self.now = millis() + 20
        return result, self.j.get("action", job.id).data

    def register(self, field, equals):
        request = spec(file(self.path.name, test="field", field=field, equals=equals), horizon=60000)
        return "printf '%s' '" + canonical(request) + "' | pisces-h01 predict register"

    def test_native_bash_can_keep_its_registration_and_read_back_the_measurement(self):
        deps = self.g.inbox.deps
        for version in (1, 2, 3):
            result, action = self.worker(
                "set -o pipefail\n"
                "version=$(" + self.register("version", version) + " | jq -er .id)\n"
                "rule=$(" + self.register("rule", "changed" + str(version)) + " | jq -er .id)\n"
                "jq -nc --arg v \"$version\" --arg r \"$rule\" "
                "'{note:\"Compare the reading\",evidence:[$v,$r]}' | continuity keep")
            self.assertEqual(result["rc"], 0, result)
            self.assertEqual(action["state"], "finished")
            first, second = (e["receipt"] for e in action["effects"])
            self.assertEqual(self.g.cwm.basis(self.tid).refs[:2], (first, second))
            self.project()
            packet, data, _ = self.packet()
            self.assertEqual([d["source"] for d in data["deltas"]], [OBSERVER])
            outcomes = {x["prediction"]: x["status"] for x in data["cwm_review"]["measurements"]}
            self.assertEqual(outcomes[first], "verified" if version == 1 else "contradicted")
            self.assertEqual(outcomes[second], "contradicted")
            resource = "cwm." + data["deltas"][0]["segment"]
            self.assertEqual(packet.envelope["readset"][resource], version)
            if version > 1:
                self.assertFalse(deps.valid(action["readset"]))
                self.assertTrue(deps.valid(packet.envelope["readset"]))
        deps.begin([resource])
        try:
            self.assertIsNone(self.g.cwm.active())
        finally:
            deps.end([resource])
        self.assertTrue(self.g.cwm.active())
        # A matching key prefix alone never authorizes a new read.
        other = Observation("another.input", "example", 1, self.now, "updated", "private",
                            threads=(self.tid,), effects=(resource,), refs=(self.control.root,))
        self.runner.run(self.g.inbox.receive(other))
        self.assertIsNone(self.g.cwm.active())
        self.assertEqual(self.j.checksum(), replay(self.control).checksum())

    def test_keep_rejects_unrelated_receipts_and_unknown_ids_before_native_lookup(self):
        other = self.threads.open()
        ids = self.predict()
        self.threads.revise(other, self.threads.get(other)[0].version, dict(evidence=ids))
        forged = uuid4()
        code = ""
        for ref in (ids[0], forged):
            code += "printf '%s' '" + canonical(dict(evidence=[ref])) + "' | continuity keep || true\n"
        # Neither refused proposal is staged. An ordinary proposal still works.
        result, action = self.worker(code + """printf '%s' '{"note":"ordinary note"}' | continuity keep""")
        self.assertEqual(result["rc"], 0, result)
        self.assertEqual(action["refusals"], ["workset_proposal"] * 2)
        self.assertFalse(self.g.cwm.basis(self.tid).refs)
        self.assertEqual(self.threads.get(self.tid)[1].data["material"]["note"], "ordinary note")

    def test_failed_worker_never_commits_the_staged_citation(self):
        result, action = self.worker(self.register("version", 1) +
                                     " | jq -ce '{evidence:[.id]}' | continuity keep\nexit 9")
        self.assertEqual(result["rc"], 9, result)
        self.assertEqual(action["state"], "failed")
        self.assertFalse(action["refusals"] or self.g.cwm.basis(self.tid).refs)
        self.project()
        with self.session() as r:
            self.assertEqual(r.db.execute("SELECT count(*) FROM predictions").fetchone()[0], 1)
            self.assertFalse(r.db.execute("SELECT 1 FROM episodes").fetchone())

    def test_real_submit_run_anchor_and_successive_measurements(self):
        self.now = millis()
        budget.create(self.control.directory, "offline-h01", max_calls=3, max_output=512, max_seconds=120)
        self.host.broker.n = self.native
        self.project()
        packet, _, rows = self.packet()
        job = self.complete(packet, rows)

        def submit(job, k, v):
            target = file(self.path.name, test="field", field=k, equals=v)
            root = self.control.root
            req = events.request("register", spec(target, horizon=60000), root, [root])
            receipt = self.runner.run(job.submit(canonical(req).encode()))
            self.runner.run(job.audit("finished", rc=0, ended=self.now, reason=None))
            with self.session() as r:
                row = events.verify(self.control, r.store.adapter.original(r.db, receipt["id"]))
                self.assertEqual(row["causal_refs"], [req["step_id"], job.run, root])
                self.now = max(self.now, row["observed_at"])
            return receipt["id"]

        first = submit(job, "version", 1)
        self.cite(first)
        self.project()
        with self.session() as r:
            receipt = r.db.execute("SELECT * FROM decisions WHERE prediction=?", (first,)).fetchone()
            self.assertEqual(receipt["status"], "verified")
            experience._measurement(r.store, receipt["last_ref"], cited_prediction=first)
        packet, data, rows = self.packet()
        self.assertEqual(data["cwm_review"]["measurements"][0]["prediction"], first)
        job = self.complete(packet, rows)
        second = submit(job, "rule", "wrong")
        self.cite(second)
        self.project()
        _, data, _ = self.packet()
        self.assertEqual({x["prediction"] for x in data["cwm_review"]["measurements"]}, {first, second})
        self.assertEqual([d["source"] for d in data["deltas"]], [OBSERVER])

    def test_new_owner_requires_new_citation_without_duplicating_experience(self):
        ids = self.predict()
        with self.session() as r:
            define(r, "open_state")
            report = r.report(atom("open_state", "port"), self.control.root, "schedule", "report")
        self.cite(report, *ids)
        self.project()
        with self.session() as r:
            adopted = {row[0] for row in r.db.execute("SELECT id FROM episodes WHERE source='observer_adopted'")}
        self.assertEqual(len(adopted), 4)
        previous = self.j.epoch
        self.tenure.close()
        self.attach_owner()
        self.assertGreater(self.j.epoch, previous)
        self.focus(self.tid)
        self.project()
        self.assertFalse(list(self.g.inbox.relevant(self.tid)))
        self.assertFalse(self.g.cwm.basis(self.tid).refs)
        self.cite(report, *ids)
        self.project()
        self.project()
        self.assertEqual(len(self.j.items("inbox")), 4)
        _, data, _ = self.packet()
        self.assertEqual({d["source"] for d in data["deltas"]}, {OBSERVER, REPORT})
        self.assertEqual([x["source_ref"] for x in data["cwm_review"]["reports"]], [report])
        with self.session() as r:
            self.assertEqual({row[0] for row in r.db.execute(
                "SELECT id FROM episodes WHERE source='observer_adopted'")}, adopted)
        self.assertEqual(self.j.checksum(), replay(self.control).checksum())

    def test_prior_grant_or_inactive_owner_cannot_display_a_snapshot(self):
        self.cite(*self.predict())
        self.project()
        g = self.g
        self.assertTrue(list(g.inbox.relevant(self.tid)))
        with patch.object(g.inbox, "cwm", None):
            self.assertFalse(list(g.inbox.relevant(self.tid)))
            _, data, _ = self.packet()
            self.assertNotIn("observed_snapshot", str(data))
        with patch.object(g.cwm, "holder", ("another", self.j.grant, self.j.epoch)):
            self.assertIsNone(g.cwm.active())
            _, data, _ = self.packet()
            self.assertNotIn("cwm_review", data)
            self.assertNotIn("observed_snapshot", str(data))

    def test_deepseek_admission_checks_only_presented_frames_without_transport(self):
        """Reach Gateway._dispatch and the wire verifier. Stop before reservation."""
        self.cite(*self.predict())
        self.project()
        g = self.g
        captured = []

        class Captured(Exception):
            pass

        def stop(packet, *_args, **_kwargs):
            captured.append(packet)
            raise Captured

        async def offer():
            item = Pending(uuid4(), invoke(self.tid), asyncio.get_running_loop().create_future(), self.j.clock())
            plan = g.arbiter.decide([Ready(self.tid)])
            with patch.object(g.ledger, "reserve", side_effect=stop), self.assertRaises(Captured):
                await g._dispatch(item, plan)
            await g.compiler.workspace.drain()

        self.runner.run(offer())
        packet, = captured
        self.assertEqual(packet.envelope["provider"], "deepseek")
        data = read(packet.validate(g.grant.backends["deepseek"])["messages"][-1])
        self.assertEqual([d["source"] for d in data["deltas"]], [OBSERVER])
        self.assertEqual(len(data["cwm_review"]["measurements"]), 2)
        self.assertNotIn("observed_snapshot", str(data.get("image_workspace")))
        self.assertFalse(self.j.items("unit") or self.j.items("reply") or self.g.runner)

    def test_legacy_paired_grant_cannot_use_cwm(self):
        from pisces_h01.continuity.common_workspace import policy_bound
        signed = self.g.grant
        old = replace(signed, scheduling=replace(signed.scheduling, measured_routing=False,
                      common_projection=False, h02_dynamics=False, shared_mind=False))
        self.assertFalse(old.research_inbox)
        policy_bound(signed, dict(included=[dict(common_projection=True)]))
        policy_bound(old, dict(included=[]))
        for manifest in (dict(included=[dict(kind="cwm_review")]),
                         dict(included=[], cwm_witnesses={"reports": [], "snapshots": []})):
            policy_bound(signed, manifest)
            with self.assertRaisesRegex(Rejected, "cwm_owner_scope"):
                policy_bound(old, manifest)

    def test_local_observation_does_not_preempt_the_active_author(self):
        with self.session() as r:
            define(r, "open_state")
            report = r.report(atom("open_state", "west"), self.control.root, "chart", "entry")
        self.cite(report, *self.predict())
        self.project()
        g, j = self.g, self.j
        idle = dict(activation=dict(grant=j.grant, epoch=j.epoch), active=dict(thread=self.tid))
        pending = SimpleNamespace(e=dict(role="monolith", thread=self.tid), presented=True,
                                  stopped=False, steered=set(), packet=SimpleNamespace(manifest=dict(shown=[])))
        with patch.object(g, "active", pending), patch.object(g.image_cognition, "_idle_state",
                return_value=(None, idle, None)), patch.object(g, "_interrupt") as interrupt, \
                patch.object(g, "steer") as steer:
            while self.runner.run(g.inbox.project(self.loop.route)):
                pass
            interrupt.assert_not_called()
            steer.assert_not_called()
        self.assertEqual({row.data["observation"]["source"] for _, row in g.inbox.relevant(self.tid)},
                         {OBSERVER, REPORT})
        self.assertFalse(j.items("unit") or j.items("reply"))

    def test_retracted_report_cannot_still_authorize_a_tool(self):
        with self.session() as r:
            define(r, "open_state")
            source = r.report(atom("open_state", "west"), self.control.root, "chart", "entry")
        self.cite(source)
        self.project()
        packet, data, rows = self.packet()
        self.assertEqual(data["cwm_review"]["reports"][0]["source_ref"], source)
        job = self.complete(packet, rows)
        with self.session() as r:
            r.contract([source], "withdrawn")
        self.assertFalse(self.g.valid(job.u))
        self.assertFalse(self.g.controls.status())
        self.assertFalse(self.j.items("reply") or self.j.items("part"))

    def test_a_new_uncited_measurement_fences_the_old_snapshot_only(self):
        self.cite(*self.predict())
        self.project()
        packet, _, rows = self.packet()
        job = self.complete(packet, rows)
        self.path.write_text('{"version": 2, "rule": "new"}')
        with self.session() as r:
            r.probe(self.path.name, "version")
        self.assertFalse(self.g.valid(job.u))
        self.assertFalse(self.g.controls.status())
        _, data, _ = self.packet()
        self.assertNotIn("observed_snapshot", str(data))

    def test_partial_observation_invalidates_without_guessing_the_other_field(self):
        with self.session() as r:
            a = r.probe(self.path.name, "version")
            b = r.probe(self.path.name, "rule")
        self.cite(a, b)
        self.project()
        self.path.write_text('{"version": 3, "rule": "private-unseen"}')
        with self.session() as r:
            c = r.probe(self.path.name, "version")
        self.cite(c)
        self.project()
        self.project()
        _, data, _ = self.packet()
        self.assertEqual(len(self.j.items("inbox")), 2)
        self.assertIn("snapshot_invalidated", str(data["deltas"]))
        self.assertNotIn("observed_snapshot", str(data))
        self.assertNotIn("private-unseen", str(data))
        with self.session() as r:
            self.assertEqual(r.db.execute("SELECT count(*) FROM episodes WHERE source='observer_adopted'").fetchone()[0], 3)
            r.drain()
            self.assertEqual(state_digest(r.db), runtime.replay(self.control)["digest"])

    def test_unanswered_criterion_expires_without_inventing_a_result(self):
        with self.session() as r:
            forecast_id = forecast(r, file(self.path.name, test="field", field="missing", equals=5),
                                   horizon=2000)
        self.cite(forecast_id)
        self.project()
        _, data, _ = self.packet()
        q, = data["cwm_review"]["questions"]
        self.assertEqual(q["prediction"], forecast_id)
        self.assertEqual(q["missing"], "unknown")
        self.now = q["expires_at"] + 1
        self.project()
        _, data, _ = self.packet()
        self.assertNotIn("cwm_review", data)
        with self.session() as r:
            self.assertFalse(r.db.execute("SELECT 1 FROM episodes").fetchone())

    def test_current_snapshot_does_not_survive_an_uncited_new_field(self):
        self.cite(*self.predict())
        self.project()
        packet, data, _ = self.packet()
        self.assertEqual([x["source"] for x in data["deltas"]], [OBSERVER])
        self.assertTrue(any(x["kind"] == "cwm_card" for x in packet.manifest["omitted"]))
        self.path.write_text('{"version": 2, "rule": "changed"}')
        self.now += 10
        with self.session() as r:
            r.probe(self.path.name, "version")
        after, data, _ = self.packet()
        self.assertNotIn("observations", data.get("cwm_review", {}))
        self.assertNotIn("observed_snapshot", str(data))
        self.assertIn("cwm_snapshot", [x["kind"] for x in after.manifest["omitted"]])
        self.assertEqual(after.manifest["shown"], [])
        self.assertTrue(set(after.envelope["readset"]) >= set(packet.envelope["readset"]))

    def test_selected_stage_matches_prior_without_creating_a_prediction(self):
        self.cite(*self.predict())
        self.project()
        changed = b'{"version": 2, "rule": "changed"}'
        with self.session() as r:
            pid = forecast(r, file(self.path.name, test="sha256", equals=stamp(changed)),
                           prob=.67, horizon=8000)
        self.cite(pid)
        self.g.compiler.workspace.refresh(reader=self.tid)
        packet, data, rows = self.packet()
        preview = data["cwm_review"]["prospective"]
        self.assertEqual(preview["probability_yes"], .67)
        self.assertEqual(preview["prediction"], pid)
        job = self.complete(packet, rows)
        root = self.home / "staging"
        root.mkdir()
        stage = Stage(self.control, self.native.repo, root)
        (root / self.path.relative_to(self.control.identity)).write_bytes(changed)
        plan, = stage.compare()
        self.assertIsNone(match(self.g.cwm, job.u, stage, [replace(plan, after="a" * 64)]))
        with patch.object(runtime.Runtime, "probe", side_effect=AssertionError("extra probe")):
            self.runner.run(job.publish(stage))
        self.runner.run(job.audit("finished", rc=0, ended=self.now, reason=None))
        record = self.j.get("action", job.id).data
        self.assertEqual(record["measurement_plan"]["prediction"], pid)
        self.assertEqual(record["measurement_plan"]["worker_attribution"], "unknown")
        self.assertEqual(self.path.read_bytes(), changed)
        with self.session() as r:
            self.assertEqual(r.db.execute("SELECT count(*) FROM predictions").fetchone()[0], 3)
            self.assertEqual(r.db.execute("SELECT status FROM decisions WHERE prediction=?",
                                          (pid,)).fetchone()[0], "pending")
        self.project()
        _, after, _ = self.packet()
        self.assertTrue(any(x["prediction"] == pid and x["status"] == "verified"
                            for x in after["cwm_review"]["measurements"]))

    def test_measurement_history_current_snapshot_and_cold_replay(self):
        ids = self.predict()
        self.cite(*ids)
        self.assertEqual(self.g.cwm.active().refs, tuple(ids))
        with patch.object(runtime.Runtime, "probe", autospec=True, side_effect=runtime.Runtime.probe) as calls:
            self.project()
            self.assertEqual(calls.call_count, 2)
            self.project()
            self.assertEqual(calls.call_count, 2)
        self.assertEqual(len(self.j.items("inbox")), 1)
        packet, data, _ = self.packet()
        self.assertEqual([d["source"] for d in data["deltas"]], [OBSERVER])
        self.assertNotIn('"observed_snapshot"', str(data.get("image_workspace")))
        review = data["cwm_review"]
        self.assertEqual({m["status"] for m in review["measurements"]}, {"verified", "contradicted"})
        self.assertEqual({m["prediction"] for m in review["measurements"]}, set(ids))
        self.assertEqual(len(review["observations"]), 2)
        self.assertEqual(review["goal_outcome"], "unknown")
        self.assertIsNone(review["authority"])
        self.assertTrue(any(x["kind"] == "cwm_review" for x in packet.manifest["included"]))
        with self.session() as r:
            r.drain()
            self.assertEqual(r.db.execute("SELECT count(*) FROM episodes WHERE source='observer_adopted'").fetchone()[0], 4)
            self.assertFalse(experience.episodes(r.db, {}))
            with self.assertRaisesRegex(Rejected, "isolated_adoption_scope"):
                r.adopt_observation(review["measurements"][0]["measurement"])
            with self.assertRaisesRegex(Rejected, "isolated_adoption_scope"):
                r.adopt_prediction_measurement(review["measurements"][0]["resolution"])
            digest = state_digest(r.db)
        with patch.object(runtime.Runtime, "probe", side_effect=AssertionError("replay probe")):
            self.assertEqual(runtime.replay(self.control)["digest"], digest)
            self.assertEqual(self.j.checksum(), replay(self.control).checksum())
        self.assertFalse(self.j.items("unit") or self.j.items("part") or self.j.items("reply"))

    def test_busy_board_preserves_conflicting_pairs_and_only_pins_presented_evidence(self):
        measurements = self.predict()
        reports = []
        with self.session() as r:
            define(r, "open_state")
            for place in ("north", "south"):
                prop = atom("open_state", place)
                reports.append(r.report(prop, self.control.root, "logbook", "recorded",
                                        source_class="document_claim"))
                reports.append(r.report(prop, self.control.root, "timetable", "reported", polarity=False))
            checks = [forecast(r, file(self.path.name, test="field", field=k, equals="written"),
                               horizon=10000) for k in ("room", "test", "report")]
        self.cite(*measurements, *reports, *checks)
        self.project()
        with self.session() as r:
            desired = forecast(r, file(self.path.name, test="sha256", equals=stamp(b"changed")),
                               horizon=8000)
        self.cite(desired)
        self.g.compiler.workspace.refresh(reader=self.tid)
        packet, data, _ = self.packet()
        review = data["cwm_review"]
        self.assertTrue(review["partial"])
        self.assertLessEqual(len(canonical(review).encode()), 4096)
        self.assertEqual(len(review["conflicts"]), 2)
        self.assertEqual({x for c in review["conflicts"] for x in c["refs"]}, set(reports))
        self.assertEqual(packet.manifest["cwm_witnesses"]["reports"], sorted(reports))
        self.assertEqual(review["prospective"]["prediction"], desired)
        self.assertTrue(review["observations"] and review["measurements"] and review["questions"])
        part, = (p for p in packet.manifest["included"] if p["kind"] == "cwm_review")
        presented = {q["prediction"] for q in review["questions"]}
        self.assertLess(presented, set(checks))
        self.assertEqual(set(part["refs"]) & set(checks), presented)
        self.assertIn(dict(kind="cwm_review", why="capacity"), packet.manifest["omitted"])

    def test_reports_remain_attributed_and_conflicts_require_both_live_claims(self):
        with self.session() as r:
            define(r, "open_state")
            prop = atom("open_state", "north")
            positive = r.report(prop, self.control.root, "chart", "entry", source_class="document_claim")
            negative = r.report(prop, self.control.root, "account", "entry", polarity=False)
        self.cite(positive, negative)
        self.project()
        _, data, _ = self.packet()
        self.assertEqual([d["source"] for d in data["deltas"]], [REPORT])
        review = data["cwm_review"]
        self.assertEqual({x["source_ref"] for x in review["reports"]}, {positive, negative})
        self.assertFalse(any(x["truth_verified"] for x in review["reports"] + review["conflicts"]))
        self.assertEqual(len(review["conflicts"]), 1)
        with self.session() as r:
            r.contract([negative], "retracted")
        self.project()
        _, data, _ = self.packet()
        self.assertNotIn("conflicts", data["cwm_review"])
        self.assertEqual([x["source_ref"] for x in data["cwm_review"]["reports"]], [positive])

    def test_withdrawn_reports_free_space_for_the_next_current_cited_report(self):
        with self.session() as r:
            define(r, "open_state")
            reports = [r.report(atom("open_state", place), self.control.root, "schedule", "entry")
                       for place in ("north", "south", "east", "west", "central")]
        self.cite(*reports)
        self.project()
        packet, data, rows = self.packet()
        self.assertEqual([x["source_ref"] for x in data["cwm_review"]["reports"]], reports[:4])
        job = self.complete(packet, rows)

        with self.session() as r:
            r.contract([reports[0]], "withdrawn")
        self.assertFalse(self.g.valid(job.u))
        self.project()

        new_packet, data, _ = self.packet()
        self.assertEqual([x["source_ref"] for x in data["cwm_review"]["reports"]], reports[1:])
        self.assertEqual(new_packet.manifest["cwm_witnesses"]["reports"], sorted(reports[1:]))
        self.assertEqual(self.j.checksum(), replay(self.control).checksum())

    def test_atomic_report_correction_requires_a_cited_withdrawal_parent(self):
        with self.session() as r:
            define(r, "open_state")
            old = r.report(atom("open_state", "west"), self.control.root, "schedule", "entry")
            current = r.report(atom("open_state", "east"), self.control.root, "schedule",
                               "corrected", withdraw=[old])
        self.cite(current)
        self.project()
        _, data, _ = self.packet()
        self.assertNotIn("reports", data.get("cwm_review", {}))

        self.cite(old, current)
        self.project()
        packet, data, _ = self.packet()
        self.assertEqual([x["source_ref"] for x in data["cwm_review"]["reports"]], [current])
        self.assertEqual(packet.manifest["cwm_witnesses"]["reports"], [current])
        self.assertNotIn(old, canonical(data["cwm_review"]))

    def test_no_citation_and_different_focus_are_not_consent(self):
        ids = self.predict()
        other = self.threads.open()
        self.focus(other)
        self.cite(*ids)
        self.project()
        self.assertFalse(self.j.items("inbox"))
        with self.session() as r:
            self.assertFalse(r.db.execute("SELECT 1 FROM episodes").fetchone())
        self.focus(self.tid)
        self.project()
        self.assertEqual(len(self.j.items("inbox")), 1)
        _, data, _ = self.packet(thread=other)
        self.assertNotIn("cwm_review", data)
        self.assertFalse(any(d["source"] == OBSERVER for d in data["deltas"]))
        self.g.compiler.pair_digest = hashed("another pairing")
        self.assertIsNone(self.g.cwm.active())
        with self.assertRaises(Rejected):
            self.g.cwm.basis(self.tid)
