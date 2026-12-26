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


CHECKS = {
    "exploration": (True, False, 1, "rounds"),
    "exploration_disabled": (False, False, 0, "quiet"),
    "operator_paused": (True, True, 0, "pause"),
    "integrated_empty_room": (True, False, 0, "pause"),
}


class AutonomyPreflight(AsyncCase):
    def exercise(self, arm):
        enabled, pause, expected, phase = CHECKS[arm]
        integrated = arm == "integrated_empty_room"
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
            self.assertEqual(list(ordinary(journal, journal.clock())), [])
            gate.providers["deepseek"] = DeepSeek(provider.profile, transport)
            observer = ObservationStream(self.control, gate.grant.id)
            async with Host(gate, self.native) as host:
                if pause:
                    await gate.control("pause")
                owner = Cognition(host)
                if integrated:
                    task = asyncio.create_task(owner.run())
                    try:
                        await asyncio.sleep(3)
                    finally:
                        await gate.control("pause")
                    report = await asyncio.wait_for(task, 15)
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
            self.assertEqual(kinds.count("action.terminal"), expected)
            self.assertEqual(len(journal.items("action")), expected)
            independent_readback = marker.read_bytes() if marker.exists() else None
            self.assertEqual(independent_readback, signature if expected else None)
            if expected:
                selected = next(e for e in trace if e["kind"] == "focus.arbitration")
                choice = selected["details"]["choices"]
                self.assertEqual(len(choice), 1)
                action = next(e for e in trace if e["kind"] == "action.terminal")
                self.assertEqual(action["details"]["actions"][0]["state"], "finished")
                self.assertEqual(action["details"]["actions"][0]["thread"], choice[0]["subject"])
                self.assertNotEqual(choice[0]["subject"], setup_thread)
                self.assertLess(kinds.index("focus.arbitration"), kinds.index("focus.acquired"))
                self.assertLess(kinds.index("focus.acquired"), kinds.index("action.terminal"))

            self.results[arm] = dict(phase=phase, activity_starts=report["started"],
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
                                         projection_ms=250 if integrated else 5000),
                   options=dict(workspace=True, common_attention=integrated,
                                multi_reflections=integrated))
        final_trace = observer.poll()
        self.assertTrue(observer.stopped)
        receipts = [event for event in final_trace if event["kind"] == "runtime.stopped"]
        self.assertEqual(len(receipts), 1)
        self.assertEqual(receipts[0]["details"]["used"], expected)
        self.assertEqual(receipts[0]["details"]["pending"], [])
        self.results[arm]["signed_trace_kinds"].extend(event["kind"] for event in final_trace)

    def test_exploration(self):
        self.exercise("exploration")

    def test_exploration_disabled(self):
        self.exercise("exploration_disabled")

    def test_operator_paused(self):
        self.exercise("operator_paused")

    def test_integrated_empty_room(self):
        self.exercise("integrated_empty_room")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    AutonomyPreflight.results = {}
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(AutonomyPreflight)
    outcome = unittest.TextTestRunner(verbosity=2).run(suite)
    if not outcome.wasSuccessful():
        raise SystemExit(1)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(AutonomyPreflight.results, stream, sort_keys=True, indent=2)
        stream.write("\n")
