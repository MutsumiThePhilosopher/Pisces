"""A series of different observations requires no inference about the operator's intent."""
import unittest

from continuity_fixture import AsyncCase, Provider, invoke
from deep_fixture import HTTP, call, chat
import test_managed_direct
from pisces_h01.codec import canonical, hashed
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import MIXED
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.providers.increment import confirmed, read
from pisces_h01.continuity.providers.tariff import companion
from pisces_h01.continuity.repetition import wake_review
from pisces_h01.continuity.scheduler import Scheduling
from sandbox.period_echo import verified_pair


class ObservationTail(unittest.TestCase):
    def setUp(self):
        self.jobs = [dict(state="finished", rc=0, code=hashed(["command", i]),
                          capability="staged_local", sizes=dict(stdout=80, truncated=False),
                          observed_output=hashed(["sample", i]), result=hashed(["result", i]))
                     for i in range(8)]

    def test_partial_or_ambiguous_evidence_ends_the_tail(self):
        self.assertIsNone(wake_review(self.jobs[:5]))
        for change in (
                dict(pending=True), dict(state="unknown"), dict(rc=7), dict(partial=True),
                dict(entries=[{}]), dict(explicit={"kind":"final"}), dict(refusals=["refused"]),
                dict(published=[{}]), dict(effects=[{"operation":"slack"}]),
                dict(conversation_check=True), dict(observed_output=None), dict(sizes=None),
                dict(sizes=dict(stdout=90, truncated=True)), dict(code="broken")):
            with self.subTest(change=change):
                jobs = self.jobs.copy()
                jobs[2] = dict(jobs[2], **change)
                self.assertIsNone(wake_review(jobs))

    def test_different_sources_and_commands_are_never_labelled_equal(self):
        self.jobs[0].update(capability="memory_read")
        self.jobs[1].update(capability="world_query")
        review = wake_review(self.jobs)
        self.assertEqual(review["consecutive_observations"], 8)
        self.assertIsNone(review["last_confirmed_file_change_step"])
        self.assertNotIn("same_command", review)
        self.assertNotIn("matches", review)
        for row in self.jobs:
            for key in ("code", "result", "observed_output"):
                self.assertNotIn(row[key], canonical(review))


class AfterFileChange(AsyncCase):
    setUp = test_managed_direct.Direct.setUp

    def test_real_receipts_reach_provider_without_inferred_intent_or_extra_write(self):
        flash = companion(12, "synthetic")
        marker = test_managed_direct.nonce(10)
        steps = [[call("sandbox_job", "printf '%s' " + marker + " > gauge.md")]]
        for i in range(3):
            steps.append([call("sandbox_job", "printf 'measurement-%d'" % n)
                          for n in (2*i, 2*i+1)])
        steps += [[call("sandbox_job", "printf 'one more observation'")],
                  [call("sandbox_job", "FINAL='Finished.'")]]
        seen = []

        def respond(calls):
            state = read(confirmed(calls[-1]["messages"]))
            review = state.get("current_wake", {}).get("review")
            seen.append(review)
            self.assertNotIn("repeated_observation", state)
            return chat(tools=steps[len(calls)-1])

        async def scenario(j, thread, gate, provider):
            wire = HTTP(respond)
            gate.providers["deepseek"] = DeepSeek(flash, wire)
            async with Host(gate, self.native) as host:
                await Paired(host, self.store, self.start).poll()
                with self.store.locked():
                    gate.compiler.pair_digest = verified_pair(
                        self.store, j.instance, self.store.verify()["binding"])
                gate.sessions.bind(invoke(thread, preferred_backend="deepseek"))
                result = await host.step(thread)
                if wire.failure:
                    raise wire.failure
                self.assertEqual(result.finish, "local_final")
                self.assertEqual(seen[:4], [None] * 4)
                self.assertEqual([m["consecutive_observations"] for m in seen[4:]], [6, 7])
                self.assertEqual([m["last_confirmed_file_change_step"] for m in seen[4:]], [1, 1])
                self.assertNotIn(marker, canonical(seen))
                self.assertNotIn("gauge.md", canonical(seen))
                self.assertEqual((self.native.work / "gauge.md").read_text(), marker)
                self.assertEqual(sum(bool(r.data.get("published")) for r in j.items("action").values()), 1)
                self.assertEqual(j.checksum(), replay(self.control).checksum())

        self.drive(scenario, calls=12, paired_dm=True, policy_version=MIXED,
                   scheduling=Scheduling(image_cognition=True), extra=(Provider(flash),),
                   options=dict(workspace=True, local_read_trials=True), tool_seconds=20,
                   inactivity_ms=120000, initiative_limit=2, duration=360000)
