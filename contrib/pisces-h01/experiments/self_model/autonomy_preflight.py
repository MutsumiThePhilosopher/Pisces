"""Exercise unassigned native activity through the offline DeepSeek wire fixture."""
import argparse
import asyncio
import io
import json
from pathlib import Path
import unittest

from continuity_fixture import AsyncCase, Provider
from deep_fixture import HTTP, chat, profile
from pisces_h01.continuity.cognitiond import Cognition, ordinary
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.providers.secure_http import Pipe
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from test_managed_native import bash

from experiments.self_model.observe_autonomy import ObservationStream
from experiments.self_model.score_autonomy import audit


CHECKS = {
    "exploration": (True, False, 1, "rounds"),
    "exploration_disabled": (False, False, 0, "quiet"),
    "operator_paused": (True, True, 0, "pause"),
    "integrated_empty_room": (True, False, 0, "pause"),
    "integrated_current_history": (True, False, 1, "rounds"),
    "integrated_revised_history": (True, False, 0, "pause"),
    "integrated_idle_scoped_stop": (True, False, 0, "monolith_stopped"),
    "integrated_idle_drain": (True, False, 0, "drain"),
}


def seed_history(threads, revised):
    dawn = threads.open("Dawn observation", delta={"note": "A manual tide gauge showed 17 units."})
    noon = threads.open("Noon observation", delta={"note": "A manual tide gauge showed 21 units."})
    subject = threads.open("Tide gauge observations")
    refs = [threads.get(source)[1].ref for source in (dawn, noon)]
    threads.revise(subject, 1, {"impression": dict(cue="tide gauge", statement="Two readings differ.",
                   assessment="tentative", supports=refs, challenges=[])}, impression_refs=refs)
    if revised:
        threads.revise(dawn, threads.get(dawn)[0].version, {"note": "This gauge was recalibrated."})
    for source in (dawn, noon):
        threads.transition(source, threads.get(source)[0].version, "archived", "retained observation")
    threads.transition(subject, threads.get(subject)[0].version, "dormant", "no open request")
    return subject


class AutonomyPreflight(AsyncCase):
    integrated_projection_ms = 60_000

    def exercise(self, arm):
        enabled, pause, expected, phase = CHECKS[arm]
        integrated = arm.startswith("integrated_")
        with_history = arm in ("integrated_current_history", "integrated_revised_history")
        marker = self.native.work / "exploration.marker"
        signature = b"synthetic-readback"
        reply = bash("printf '%s' synthetic-readback > exploration.marker\nFINAL='local experiment'")
        transport = HTTP([chat(reply)])
        observer = None

        async def run(journal, setup_thread, gate, provider):
            nonlocal observer
            threads = Threads(journal)
            threads.transition(setup_thread, journal.get("thread", setup_thread).version,
                               "archived", "fixture setup closed before scheduling")
            reflection = seed_history(threads, arm == "integrated_revised_history") if with_history else None
            self.assertEqual(list(ordinary(journal, journal.clock())), [])
            gate.providers["deepseek"] = DeepSeek(provider.profile, transport)
            observer = ObservationStream(self.control, gate.grant.id)
            async with Host(gate, self.native) as host:
                if pause:
                    await gate.control("pause")
                owner = Cognition(host)
                if integrated and not expected:
                    task = asyncio.create_task(owner.run())
                    try:
                        await asyncio.sleep(3)
                    finally:
                        if arm == "integrated_idle_scoped_stop":
                            await gate.control("stop", "monolith")
                        elif arm == "integrated_idle_drain":
                            await gate.drain()
                        else:
                            await gate.control("pause")
                    report = await asyncio.wait_for(task, 3)
                else:
                    report = await asyncio.wait_for(owner.run(), 30)
            self.assertEqual((report["phase"], report["started"], report["ended"]),
                             (phase, expected, expected), report)
            self.assertEqual(len(transport.calls), expected)
            self.assertEqual(len(journal.items("unit")), expected)
            self.assertFalse(gate.ledger.pending())
            self.assertEqual(offline_codex.calls, [])
            pipe = Pipe(io.BytesIO(), io.BytesIO(), gate.grant, live=False)
            self.assertEqual(pipe.approved(gate.grant), not integrated)
            self.assertEqual(replay(self.control).checksum(), journal.checksum())

            trace = observer.poll()
            kinds = [event["kind"] for event in trace]
            self.assertEqual(kinds.count("focus.arbitration"), expected)
            self.assertEqual(kinds.count("focus.acquired"), expected)
            self.assertEqual(kinds.count("action.terminal"), expected, {
                "trace": kinds,
                "services": [(row.data.get("reason"), row.data.get("code"), row.data.get("errors"))
                             for row in journal.items("service").values()],
                "receipts": [(row.data["state"], row.data["receipt"].get("reason"))
                             for row in journal.items("unit").values()],
            })
            self.assertEqual(len(journal.items("action")), expected)
            elected = {item["id"] for ref in journal.order
                       if journal.events[ref]["kind"] in ("workspace.selected", "workspace.broadcast")
                       for item in journal.detail(ref)["facts"]["ranked"]
                       if item["kind"] == "common_reflection" and item["reason"] in ("selected", "retained")}
            self.assertEqual(len(elected), int(with_history and expected))
            independent_readback = marker.read_bytes() if marker.exists() else None
            self.assertEqual(independent_readback, signature if expected else None, {
                "trace": kinds,
                "actions": [(row.data["state"], row.data.get("reason"))
                            for row in journal.items("action").values()],
            })
            if expected:
                selected = next(e for e in trace if e["kind"] == "focus.arbitration")
                choice = selected["details"]["choices"]
                self.assertEqual(len(choice), 1)
                action = next(e for e in trace if e["kind"] == "action.terminal")
                self.assertEqual(action["details"]["actions"][0]["state"], "finished")
                self.assertEqual(action["details"]["actions"][0]["thread"], choice[0]["subject"])
                self.assertNotEqual(choice[0]["subject"], setup_thread)
                if reflection is not None:
                    self.assertEqual(choice[0]["subject"], reflection)
                self.assertLess(kinds.index("focus.arbitration"), kinds.index("focus.acquired"))
                self.assertLess(kinds.index("focus.acquired"), kinds.index("action.terminal"))

            self.results[arm] = dict(phase=phase, activity_starts=report["started"],
                                     elected_reflections=len(elected),
                                     fixture_http_calls=len(transport.calls),
                                     external_model_calls=0, native_actions=len(journal.items("action")),
                                     independent_readback=independent_readback is not None,
                                     replay=True, signed_trace_kinds=kinds)

        async def reject(*_):
            self.fail("the offline reference backend received a request")

        offline_codex = Provider(Backend("codex", "gpt-offline-terra", "codex_ephemeral", 1,
                                         ("synthetic",), max_output=1024), reject)
        self.drive(run, profile=profile(calls=3), extra=(offline_codex,) if integrated else (),
                   calls=3, rounds=1,
                   scheduling=Scheduling(image_cognition=integrated, exploration=enabled,
                                         h02_dynamics=integrated, self_model=integrated,
                                         projection_ms=self.integrated_projection_ms if integrated else 5000),
                   options=dict(workspace=True, common_attention=integrated,
                                multi_reflections=integrated))
        final_trace = observer.poll()
        self.assertTrue(observer.stopped)
        receipts = [event for event in final_trace if event["kind"] == "runtime.stopped"]
        self.assertEqual(len(receipts), 1)
        self.assertEqual(receipts[0]["details"]["used"], expected)
        self.assertEqual(receipts[0]["details"]["pending"], [])
        self.results[arm]["signed_trace_kinds"].extend(event["kind"] for event in final_trace)
        audited = audit(self.control, observer.grant)
        self.assertEqual(audited["signed_window"], "PARTIAL", audited)
        self.assertEqual(audited["activity_starts"], expected)
        self.assertEqual(audited["model_input_presentations"], expected)
        self.assertEqual(audited["finished_actions"], expected)
        self.assertEqual(audited["external_model_identity"], "NOT_VERIFIED")
        self.results[arm]["two_hour_window"] = audited["signed_window"]

    def test_exploration(self):
        self.exercise("exploration")

    def test_exploration_disabled(self):
        self.exercise("exploration_disabled")

    def test_operator_paused(self):
        self.exercise("operator_paused")

    def test_integrated_empty_room(self):
        self.exercise("integrated_empty_room")

    def test_integrated_current_history(self):
        self.exercise("integrated_current_history")

    def test_integrated_revised_history(self):
        self.exercise("integrated_revised_history")

    def test_integrated_idle_scoped_stop(self):
        self.exercise("integrated_idle_scoped_stop")

    def test_integrated_idle_drain(self):
        self.exercise("integrated_idle_drain")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--arm", choices=tuple(CHECKS), help="Run a single diagnostic arm")
    parser.add_argument("--integrated-projection-ms", choices=(250, 60_000), type=int, default=60_000)
    args = parser.parse_args()
    AutonomyPreflight.results = {}
    AutonomyPreflight.integrated_projection_ms = args.integrated_projection_ms
    suite = (unittest.TestSuite([AutonomyPreflight("test_" + args.arm)]) if args.arm else
             unittest.defaultTestLoader.loadTestsFromTestCase(AutonomyPreflight))
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    if not outcome.wasSuccessful():
        raise SystemExit(1)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(AutonomyPreflight.results, stream, sort_keys=True, indent=2)
        stream.write("\n")
