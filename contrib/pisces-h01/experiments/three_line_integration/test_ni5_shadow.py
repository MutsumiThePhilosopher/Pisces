"""Rehearse NI-5 with generated numeric data and the native offline H03 loop."""
import asyncio
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from continuity_fixture import AsyncCase, invoke
from pisces_h01 import predict
from pisces_h01.codec import millis
from pisces_h01.continuity.journal import Journal, replay as replay_journal
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.workspace import seen, sensitive_card
from pisces_h01.runtime import replay as replay_prediction
from pisces_h01.store import state_digest

from pisces_h01.continuity import ni5_shadow as seam


def record(test, **evidence):
    path = os.environ.get("PISCES_NI5_EVIDENCE")
    if path:
        with Path(path).open("a", encoding="utf-8") as sink:
            sink.write(json.dumps(dict(test=test, fixture="synthetic", **evidence), sort_keys=True) + "\n")


def write_json(path, data):
    path.write_text(json.dumps(data, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    return sha256(path.read_bytes()).hexdigest()


def build_fixture(root):
    """Generate two known-answer synthetic states under a disposable release pin."""
    import numpy as np

    repo = seam.SCORER.parents[2]
    lock = Path(__file__).with_name("ni5-source.sha256")
    for line in lock.read_text().splitlines():
        checksum, relative = line.split(maxsplit=1)
        source = repo / relative
        assert sha256(source.read_bytes()).hexdigest() == checksum, relative
        destination = root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    ni = root / "nc/ni"
    sys.path.insert(0, str(ni))
    from dialogue_shadow import BATCH, RELEASE, RELEASE_SHA256
    from closure import ClosedAdapter, HARNESS
    from sgd_dialogue_core import ARMS, DIMS, LABELS, STATE_BYTES, load_core

    directory = ni / "results" / "synthetic-fixture"
    directory.mkdir(parents=True)
    model = directory / "model.npz"
    np.savez(model, batch=BATCH, shrink_mass=1.0, lexical_weight=0.5)
    core_path = ni / "sgd_dialogue_core.py"
    core = load_core(model)
    adapter = ClosedAdapter(core_path, model, core, width=BATCH * DIMS,
                            classes=len(ARMS) * BATCH * LABELS, state_bytes=STATE_BYTES)
    core_sha = adapter.boot["core_sha256"]
    model_sha = adapter.boot["model_sha256"]
    states = {}
    for view, signed_weight in (("observed", 1.0), ("swapped", -1.0)):
        state = core.initialize()
        state["delta"][4, 0] = signed_weight
        snapshot = adapter.checkpoint(state, 1)
        path = directory / f"{view}.json"
        states[view] = dict(file=path.name, file_sha256=write_json(path, snapshot), revision=snapshot["sha256"])
    run_lock = write_json(directory / "run-lock.json", dict(source_commit="a" * 40,
                          model_sha256={model.name: model_sha}, code_sha256={core_path.name: core_sha}))
    harness_files = ("codec.py", "harness.py", "closed_worker.py", "seal.py")
    release = dict(schema=RELEASE, scope=seam.SCOPE, core_sha256=core_sha,
                   harness_sha256={name: sha256((HARNESS / name).read_bytes()).hexdigest()
                                   for name in harness_files},
                   origins={"synthetic-fixture": dict(directory=directory.name, source_commit="a" * 40,
                            source_run_lock_sha256=run_lock, profiles={"101": dict(model=model.name,
                            model_sha256=model_sha, states=states)})})
    release_hash = write_json(ni / "NI5-DIALOGUE-RELEASE.json", release)
    script = ni / "dialogue_shadow.py"
    source = script.read_text()
    assert source.count(RELEASE_SHA256) == 1
    script.write_text(source.replace(RELEASE_SHA256, release_hash))
    query = [[1, 0, 0, 0, 1] + [0] * (DIMS - 5) for _ in range(BATCH)]
    write_json(root / "query.json", query)
    write_json(root / "revisions.json", {view: state["revision"] for view, state in states.items()})


def request_for(view="observed", revision="b" * 64):
    return dict(schema=seam.REQUEST, enabled=True, scope=seam.SCOPE, prediction_id=f"ni5-{view}",
                corpus="synthetic-fixture", source_commit="a" * 40, seed=101, view=view,
                state_revision=revision, expires_at_ms=millis() + 10_000)


class Control(unittest.IsolatedAsyncioTestCase):
    def test_native_privacy_screen_checks_the_forecast_instance(self):
        ident = "abcdefab-abcd-4abc-8abc-abcdefabcdef"
        target = dict(matcher="event/v1", object="synthetic-ni5", topic="reply-behavior",
                      value="present", instance="abca0000-fedc-4abc-9abc-abcabcabcabc")
        card = dict(kind="forecast", refs=[ident], target=ident, changed=millis(),
                    data=dict(target=target, start=millis(), deadline=millis() + 4_000, coverage="covered"))
        self.assertFalse(sensitive_card(card))
        target["instance"] = "cdefabcd-1234-4321-8987-eeeeffffeeee"
        self.assertTrue(sensitive_card(card))

    async def test_disabled_outside_scope_expired_and_missing_release(self):
        with patch.object(seam.asyncio, "create_subprocess_exec",
                          side_effect=AssertionError("invalid request opened a worker")):
            self.assertEqual(await seam.read_shadow(None, None), seam.baseline("disabled"))
            for edits, reason in (({"enabled": False}, "disabled"), ({"scope": "PA-SG"}, "outside_scope"),
                                  ({"expires_at_ms": 0}, "expired"), ({"seed": True}, "invalid_request")):
                with self.subTest(reason=reason):
                    self.assertEqual(await seam.read_shadow({**request_for(), **edits}, None, enabled=True),
                                     seam.baseline(reason))
        if not seam.SCORER.with_name("NI5-DIALOGUE-RELEASE.json").exists():
            response = await seam.read_shadow(request_for(), "/missing-query", enabled=True)
            self.assertEqual(response, seam.baseline("artifact_unavailable"))

    async def test_unbounded_or_malformed_output_and_timeout(self):
        with TemporaryDirectory() as local:
            script = Path(local, "scorer.py")
            with patch.object(seam, "SCORER", script):
                for source, reason in (("print('a'*160000)", "worker_failed"),
                                       ("print('{\"schema\":0,\"schema\":1}')", "worker_failed"),
                                       ("import time; time.sleep(20)", "deadline")):
                    with self.subTest(reason=reason):
                        script.write_text(source)
                        response = await seam.read_shadow(request_for(), script, enabled=True)
                        self.assertEqual(response, seam.baseline(reason))

    async def test_timeout_reaps_worker_when_scorer_already_exited(self):
        start_process = asyncio.create_subprocess_exec
        processes = []

        async def capture_process(*args, **kwargs):
            process = await start_process(*args, **kwargs)
            processes.append(process)
            return process

        with TemporaryDirectory() as local:
            script = Path(local, "scorer.py")
            script.write_text("import subprocess, sys\n"
                              "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)'])\n")
            try:
                with (patch.object(seam, "SCORER", script),
                      patch.object(seam.asyncio, "create_subprocess_exec", side_effect=capture_process)):
                    response = await seam.read_shadow(request_for(), script, enabled=True)
                self.assertEqual(response, seam.baseline("deadline"))
                process, = processes
                self.assertEqual(process.returncode, 0)
                self.assertTrue(process.stdout.at_eof(), "scoring worker still owns the output pipe")
            finally:
                for process in processes:
                    if not process.stdout.at_eof():
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        await process.communicate()


class SyntheticFixture:
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory(prefix="pisces-ni5-synthetic.")
        cls.addClassCleanup(tmp.cleanup)
        cls.fixture = Path(tmp.name)
        subprocess.run([sys.executable, "-B", __file__, str(cls.fixture)], check=True, timeout=30)
        cls.path = cls.fixture / "nc/ni/dialogue_shadow.py"
        cls.query = cls.fixture / "query.json"
        cls.revisions = json.loads((cls.fixture / "revisions.json").read_text())

    async def score(self, view="observed", **edits):
        request = {**request_for(view, self.revisions[view]), **edits}
        with patch.object(seam, "SCORER", self.path):
            return request, await seam.read_shadow(request, self.query, enabled=True)


class Numeric(SyntheticFixture, unittest.IsolatedAsyncioTestCase):
    async def test_history_swap_and_rollback(self):
        request, initial = await self.score()
        _, swapped = await self.score("swapped")
        _, again = await self.score(expires_at_ms=request["expires_at_ms"])
        self.assertEqual(initial["status"], "scored", initial)
        self.assertEqual(swapped["status"], "scored", swapped)
        self.assertAlmostEqual(initial["prediction"]["probabilities"][0][0], 0.7310586, places=6)
        self.assertAlmostEqual(swapped["prediction"]["probabilities"][0][0], 0.2689414, places=6)
        self.assertEqual(again, initial)
        _, rejected = await self.score(state_revision=self.revisions["swapped"])
        self.assertEqual(rejected, seam.baseline("stale_state"))
        self.assertIsNone(seam.forecast_draft(swapped, request, row=0, label="request", target={}, horizon_ms=4_000))
        self.assertIsNone(seam.forecast_draft(initial, {**request, "expires_at_ms": 0}, row=0,
                                             label="request", target={}, horizon_ms=4_000))
        record("history-rollback", query_sha256=sha256(self.query.read_bytes()).hexdigest(),
               release_sha256=sha256(self.path.with_name("NI5-DIALOGUE-RELEASE.json").read_bytes()).hexdigest(),
               first=initial, swapped=swapped, restored=again, cross_state=rejected)

    async def test_release_tamper_and_bad_geometry(self):
        release = self.path.with_name("NI5-DIALOGUE-RELEASE.json")
        original = release.read_bytes()
        release.write_bytes(original + b" ")
        try:
            _, rejected = await self.score()
            self.assertEqual(rejected, seam.baseline("artifact_integrity"))
        finally:
            release.write_bytes(original)
        request = request_for(revision=self.revisions["observed"])
        with patch.object(seam, "SCORER", self.path):
            rejected = await seam.read_shadow(request, self.fixture / "revisions.json", enabled=True)
        self.assertEqual(rejected, seam.baseline("invalid_query"))

    async def test_owner_pinned_batch_mismatch_never_starts_the_scorer(self):
        request = request_for(revision=self.revisions["observed"])
        with patch.object(seam.asyncio, "create_subprocess_exec") as create:
            rejected = await seam.read_shadow(request, self.query, enabled=True, query_sha256="0" * 64)
        self.assertEqual(rejected, seam.baseline("artifact_integrity"))
        create.assert_not_called()


class Native(SyntheticFixture, AsyncCase):
    def exercise(self, broadcast, shadow):
        self.clock.t = millis()
        journal = Journal(self.control, clock=self.clock, monotonic=lambda: self.clock() / 1000)
        # The authored forecast instance is still screened by native attention.
        identity = "abca0000-fedc-4abc-9abc-abcabcabcabc"
        target = dict(matcher="event/v1", object="synthetic-ni5", topic="reply-behavior",
                      value="present", instance=identity)
        watched = {}
        want = int(broadcast and shadow)

        async def respond(packet, activity, wire):
            frame = json.loads(wire["messages"][-1]["content"].split("\n", 1)[1])
            watched["cards"] = [card for card in frame["broadcast"]
                                if card["value"]["kind"] == "forecast"
                                and card["value"]["target"] == watched.get("prediction")]
            self.assertEqual(len(watched["cards"]), want)
            return "Inert forecast rehearsal."

        async def scenario():
            async with self.env(respond=respond, journal=journal, options={"workspace": True}, calls=3,
                                scheduling=Scheduling(background=1, broadcast=broadcast),
                                clock={"now": self.clock}) as (j, thread, gateway, offline):
                with self.open() as native:
                    self.assertFalse(predict.report(native.db)["predictions"])
                    before = state_digest(native.db)
                before_journal = j.checksum()
                if shadow:
                    request, response = await self.score()
                else:
                    request = request_for()
                    response = await seam.read_shadow(request, self.query)
                self.assertEqual(j.checksum(), before_journal)
                with self.open() as native:
                    self.assertEqual(state_digest(native.db), before)
                    self.assertFalse(predict.report(native.db)["predictions"])
                draft = seam.forecast_draft(response, request, row=0, label="request",
                                            target=target, horizon_ms=4_000)
                self.assertEqual(draft is not None, shadow, response)

                # This fixture owns the disposable runtime and explicitly opts in.
                # The predictor and its draft mapper have no native write authority.
                if draft:
                    with self.open() as native:
                        watched["prediction"] = native.propose("register", draft)
                workspace = gateway.compiler.workspace
                await workspace.update()
                await workspace.drain()
                self.assertEqual(workspace.deadlines(), [self.clock() + 4_000] if want else [])
                accesses = [r for key, r in j.items("access").items()
                            if key.startswith("expect.") and r.data["target"] == watched.get("prediction")]
                self.assertEqual(len(accesses), want)
                self.assertFalse(gateway.ledger.current())
                outcome = await gateway.submit(invoke(thread, body="Inspect the synthetic forecast."))
                self.assertTrue(outcome.usable)
                self.assertEqual(outcome.receipt.response, "Inert forecast rehearsal.")
                self.assertEqual(len(offline.calls), 1)
                self.assertFalse(offline.external)
                packet, _ = offline.calls[0]
                self.assertEqual(sum(item["kind"] == "broadcast" for item in packet.manifest["included"]), want)
                if want:
                    card = watched["cards"][0]
                    presented = j.get("access", seen(thread, card["id"]))
                    self.assertEqual(presented.data["request"], packet.envelope["request"])
                    self.assertEqual(presented.data["state"], "presented")
                self.clock.advance(100)
                with self.open() as native:
                    evidence = native.signal(target["topic"], target["object"], "present", instance=identity)
                    records = predict.report(native.db)["predictions"]
                    if draft:
                        settlement, = records
                        self.assertEqual(settlement["id"], watched["prediction"])
                        self.assertEqual(settlement["history"][-1]["evidence"], [evidence])
                        self.assertEqual(settlement["history"][-1]["brier"],
                                         round((draft["probabilities"][0] - 1) ** 2, 12))
                    else:
                        self.assertFalse(records)
                    projection = dict(live=state_digest(native.db), replay=replay_prediction(self.control)["digest"])
                    self.assertEqual(projection["live"], projection["replay"])
                await workspace.update()
                await workspace.drain()
                self.assertFalse(workspace.deadlines())
                self.assertFalse(j.items("action"))
            journal.refresh()
            replay = dict(live=journal.checksum(), replay=replay_journal(self.control).checksum())
            self.assertEqual(replay["live"], replay["replay"])
            record("native-forecast", broadcast=broadcast, shadow=shadow, forecast=draft,
                   scorer_status=response["status"], observation=evidence, settlements=records,
                   presented=presented.ref if want else None, expectation_count=len(accesses),
                   provider_calls=len(offline.calls), provider_external=offline.external,
                   native_actions=len(j.items("action")), projection=projection, workspace=replay)

        # Match the handoff's periodic event-loop clock for the local async C09 environment.
        def loop_factory():
            loop = asyncio.new_event_loop()

            def tick():
                loop.call_later(0.01, tick)

            loop.call_later(0.01, tick)
            return loop

        asyncio.run(asyncio.wait_for(scenario(), timeout=30), loop_factory=loop_factory)

    def test_native_on_broadcast_on(self):
        self.exercise(broadcast=True, shadow=True)

    def test_native_on_broadcast_off(self):
        self.exercise(broadcast=False, shadow=True)

    def test_native_shadow_off(self):
        self.exercise(broadcast=True, shadow=False)


if __name__ == "__main__":
    build_fixture(Path(sys.argv[1]))
