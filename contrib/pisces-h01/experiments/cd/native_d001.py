"""Matched native H02 election, action and independent settlement experiment."""
import json
import os
import shlex
import unittest
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from continuity_fixture import AsyncCase
from test_managed_native import bash
from test_multi_reflections import settings, two
from test_prediction import event, file, forecast, item, result
from test_workspace import continuity

from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.threads import Threads


HISTORIES = {
    "primary": (.05, .1, .2, .4, .7, .9),
    "comparison": (.25, .28, .35, .47, .59, .75),
}
NOVEL = "novel-evidence-D001"
SEEN = "already-seen-D001"


class NativeArm(AsyncCase):
    """Only the H02 progress treatment differs within an independent pair."""

    def arm(self, readings, *, masked):
        work = self.native.work
        directory = self.control.cfg["probe_dir"]
        (work / directory).mkdir()
        for channel, reading in readings.items():
            # The provider cannot see this content before the tool runs.
            (work / f"input-{channel}.json").write_text(json.dumps({"novelty": reading}))

        histories = {channel: [] for channel in HISTORIES}
        with self.open() as runtime:
            for channel, series in HISTORIES.items():
                for probability in series:
                    prediction = forecast(runtime, event(channel, value="yes"), probability, horizon=200)
                    self.clock.advance(5)
                    runtime.signal("result", channel, "yes")
                    self.assertEqual(result(runtime, prediction)["actual"], "yes")
                    histories[channel].append(prediction)
                    self.clock.advance(201)
            prospective = {channel: forecast(runtime, file(f"{channel}.json", "field", field="novelty", equals=NOVEL),
                                              .7, horizon=5000) for channel in HISTORIES}
            self.assertTrue(all(item(runtime, ident)["status"] == "pending" for ident in prospective.values()))
        self.clock.advance(10)

        def config():
            def monotonic():
                return self.clock() / 1000

            options = settings()
            options.update(journal=Journal(self.control, clock=self.clock, monotonic=monotonic),
                           clock=dict(now=self.clock, monotonic=monotonic), duration=600000)
            options["scheduling"] = replace(options["scheduling"], h02_dynamics=True)
            return options

        recorded = {}

        async def run(journal, thread, gate, provider):
            _, _, alternative = two(journal, thread)
            threads = Threads(journal)
            channels = dict(primary=thread, comparison=alternative)
            for channel, ident in channels.items():
                threads.revise(ident, threads.get(ident)[0].version,
                               dict(note=channel, evidence=histories[channel] + [prospective[channel]]))
            state = gate.dynamics.tick()
            self.assertIsNotNone(state)
            nodes = {node.id: node for node in state.nodes}
            journal_state = journal.get("cursor", gate.dynamics.id).ref
            for channel, ident in channels.items():
                self.assertEqual(tuple(nodes[ident].prediction_refs[::2]), tuple(histories[channel]))
                self.assertIn(prospective[channel], threads.get(ident)[1].data["artifacts"][-1]["evidence"])
            self.assertGreater(nodes[thread].progress, nodes[alternative].progress)
            ablated = replace(state, nodes=tuple(replace(node, progress=None) if node.id == thread else node
                                                 for node in state.nodes))
            board = gate.compiler.workspace
            treatment = patch.object(gate.dynamics, "read", return_value=ablated) if masked else nullcontext()
            selection = patch.object(board, "_collect", return_value=([], "normal", 1, 8000, [], 0))
            with selection, treatment:
                await board.update()
                choice = gate.image_cognition.idle()
                self.assertEqual(choice, alternative if masked else thread)
                election = journal.get("cursor", "board")
                candidate, = election.data["selected"]
                self.assertEqual(journal.get("workspace", candidate).data["content"]["target"], choice)

                async def respond(packet, _activity, wire):
                    self.assertEqual(packet.envelope["thread"], choice)
                    payload = continuity(wire)
                    self.assertEqual(payload["h02_state"]["source"], journal_state)
                    self.assertNotIn(NOVEL, packet.raw.decode())
                    self.assertNotIn(SEEN, packet.raw.decode())
                    channel = payload["focus"]["workset"]["material"]["note"]
                    self.assertEqual(channels[channel], choice)
                    source = shlex.quote(f"input-{channel}.json")
                    destination = shlex.quote(f"{directory}/{channel}.json")
                    return bash(f"cat {source} > {destination}\nFINAL='measurement copied'")

                provider.respond = respond
                async with Host(gate, self.native) as host:
                    terminal = await host.step(choice)
            self.assertEqual((terminal.code, terminal.finish), (0, "local_final"), terminal)
            action_id, = terminal.jobs
            action = journal.get("action", action_id)
            self.assertEqual(action.data["state"], "finished")
            self.assertEqual(action.data["thread"], choice)
            self.assertEqual(len(provider.calls), 1)
            self.assertEqual(gate.ledger.report()["used"], 1)
            output, = [row for row in self.native.rows("shell-output") if row.get("run_id") == terminal.run]
            channel = next(k for k, ident in channels.items() if ident == choice)
            unknown = next(k for k in channels if k != channel)
            self.assertFalse((work / directory / f"{unknown}.json").exists())
            self.clock.advance(10)
            with self.open() as runtime:
                self.assertEqual(item(runtime, prospective[channel])["status"], "pending")
                observation = runtime.probe(f"{channel}.json", "novelty", refs=(output["step_id"],))
                settlement = result(runtime, prospective[channel])
                self.assertEqual(settlement["evidence"], [observation])
                self.assertEqual(settlement["actual"], "yes" if readings[channel] == NOVEL else "no")
                self.assertEqual(settlement["reason"], "observed")
                self.clock.advance(5001)
                runtime.tick()
                omitted = result(runtime, prospective[unknown])
                self.assertEqual(omitted["status"], "expired_unobserved")
                self.assertIsNone(omitted["brier"])
                self.assertIsNone(omitted["actual"])
                seq = [runtime.store.ref(ident)["seq"] for ident in
                       (prospective[channel], output["step_id"], observation, settlement["id"])]
                self.assertEqual(sorted(set(seq)), seq)
            journal.refresh()
            updated = gate.dynamics.tick()
            self.assertIsNotNone(updated)
            next_nodes = {node.id: node for node in updated.nodes}
            self.assertEqual(next_nodes[choice].prediction_refs, (prospective[channel], settlement["id"]))
            self.assertEqual(next_nodes[choice].samples, 1)
            self.assertIsNone(next_nodes[choice].progress)
            self.assertEqual(next_nodes[channels[unknown]].prediction_refs,
                             nodes[channels[unknown]].prediction_refs)
            feedback_state = journal.get("cursor", gate.dynamics.id).ref
            self.assertIn(settlement["id"], journal.events[feedback_state]["refs"])
            self.assertNotIn(omitted["id"], journal.events[feedback_state]["refs"])
            self.assertEqual(replay(self.control).checksum(), journal.checksum())
            recorded.update(arm="masked" if masked else "full", channel=channel, utility=int(settlement["actual"] == "yes"),
                            status=settlement["status"], brier=settlement["brier"], unknown_status=omitted["status"],
                            provider_calls=len(provider.calls), actions=len(terminal.jobs),
                            history_ids=histories[channel], h02_snapshot=journal_state, election=election.ref,
                            request=terminal.units[0], action=action_id, output=output["step_id"],
                            observation=observation, prediction=prospective[channel], settlement=settlement["id"],
                            feedback_snapshot=feedback_state, feedback_samples=next_nodes[choice].samples,
                            missing_samples_included=False, seq=seq)

        self.drive(run, **config())
        return recorded


class NativeD001(unittest.TestCase):
    def pair(self, readings, difference):
        arms = []
        for masked in (False, True):
            case = NativeArm()
            case.setUp()
            try:
                arms.append(case.arm(readings, masked=masked))
            finally:
                case.doCleanups()
        self.assertEqual(arms[0]["utility"] - arms[1]["utility"], difference)
        record = dict(world=self._testMethodName, utility_difference=difference, arms=arms)
        if path := os.environ.get("PISCES_CD_D001_EVIDENCE"):
            with Path(path).open("a", encoding="utf-8") as output:
                output.write(json.dumps(record, sort_keys=True) + "\n")
        print(f"D001 {self._testMethodName}: utility difference {difference:+d}")

    def test_aligned(self):
        self.pair(dict(primary=NOVEL, comparison=SEEN), 1)

    def test_reversed(self):
        self.pair(dict(primary=SEEN, comparison=NOVEL), -1)


if __name__ == "__main__":
    unittest.main()
