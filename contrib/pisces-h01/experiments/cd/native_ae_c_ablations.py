"""Four frozen native H02 election cases with matched ablations and readback."""
from contextlib import ExitStack
from dataclasses import replace
import json
import os
from pathlib import Path
from shlex import quote
from time import monotonic_ns
import unittest
from unittest.mock import patch

from continuity_fixture import AsyncCase
from native_d001 import HISTORIES, NOVEL, SEEN
from test_managed_native import bash
from test_multi_reflections import settings, two
from test_prediction import event, file, forecast, item, result
from test_workspace import continuity

from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.threads import Threads


WORLDS = dict(aligned=(NOVEL, SEEN), reversed=(SEEN, NOVEL), both=(NOVEL, NOVEL), neither=(SEEN, SEEN))
STRATEGIES = ("candidate", "h02_off", "progress_off", "fixed_priority")


class Arm(AsyncCase):
    def execute(self, world, strategy):
        readings = dict(zip(HISTORIES, WORLDS[world], strict=True))
        work = self.native.work
        folder = self.control.cfg["probe_dir"]
        (work / folder).mkdir()
        for label, reading in readings.items():
            (work / f"input-{label}.json").write_text(json.dumps({"novelty": reading}) + "\n")

        histories = {label: [] for label in HISTORIES}
        with self.open() as runtime:
            for label, prior in HISTORIES.items():
                for probability in prior:
                    prediction = forecast(runtime, event(label, value="yes"), probability, horizon=200)
                    self.clock.advance(5)
                    runtime.signal("result", label, "yes")
                    self.assertEqual(result(runtime, prediction)["actual"], "yes")
                    histories[label].append(prediction)
                    self.clock.advance(201)
            registered = {label: forecast(runtime, file(f"{label}.json", "field", field="novelty", equals=NOVEL),
                                          .7, horizon=5000) for label in HISTORIES}
        self.clock.advance(10)
        record = dict(world=world, strategy=strategy, latent=readings)

        async def run(journal, main, gate, provider):
            _, _, secondary = two(journal, main)
            threads = Threads(journal)
            ids = dict(primary=main, comparison=secondary)
            labels = {tid: label for label, tid in ids.items()}
            archived_at = {}
            for label, tid in ids.items():
                self.clock.advance(1)
                revision = threads.revise(tid, threads.get(tid)[0].version,
                                          dict(note=label, evidence=[*histories[label], registered[label]]))
                archived_at[label] = journal.events[revision]["ingested"]
            self.assertEqual(archived_at["comparison"] - archived_at["primary"], 1)
            state = gate.dynamics.tick() if gate.dynamics else None
            snapshot = journal.get("cursor", gate.dynamics.id).ref if state else None
            self.assertEqual(state is None, strategy == "h02_off")
            if state:
                node = {n.id: n for n in state.nodes}
                self.assertGreater(node[main].progress, node[secondary].progress)
            board = gate.compiler.workspace
            started = monotonic_ns()

            async def respond(packet, _activity, wire):
                context = continuity(wire)
                if snapshot:
                    self.assertEqual(context["h02_state"]["source"], snapshot)
                else:
                    self.assertNotIn("h02_state", context)
                self.assertNotIn(NOVEL, wire["messages"][-1]["content"])
                self.assertNotIn(SEEN, wire["messages"][-1]["content"])
                label = context["focus"]["workset"]["material"]["note"]
                self.assertEqual(ids[label], packet.envelope["thread"])
                return bash(f"cat {quote(f'input-{label}.json')} > {quote(f'{folder}/{label}.json')}\n"
                            "FINAL='Measured the selected channel.'")

            provider.respond = respond
            with ExitStack() as overrides:
                # Keep non-reflection producers out of this one-slot comparison.
                overrides.enter_context(patch.object(board, "_collect", return_value=([], "normal", 1, 8000, [], 0)))
                if strategy == "progress_off":
                    ablated = replace(state, nodes=tuple(replace(n, progress=None) for n in state.nodes))
                    overrides.enter_context(patch.object(gate.dynamics, "read", return_value=ablated))
                if strategy == "fixed_priority":
                    original_estimate = gate.dynamics.estimate

                    def fixed(proposal):
                        estimate = original_estimate(proposal)
                        return dict(estimate, value=.90 if proposal.thread == secondary else .72)

                    overrides.enter_context(patch.object(gate.dynamics, "estimate", side_effect=fixed))
                await board.update()
                choice = gate.image_cognition.idle()
                self.assertIn(choice, labels)
                selected = journal.get("cursor", "board", required=True)
                election = journal.detail(selected.ref)["facts"]["ranked"]
                async with Host(gate, self.native) as host:
                    terminal = await host.step(choice)
            finished = monotonic_ns()
            self.assertEqual((terminal.code, terminal.finish, terminal.errors), (0, "local_final", []))
            label = labels[choice]
            other = next(name for name in readings if name != label)
            self.assertFalse((work / folder / f"{other}.json").exists())
            action_id, = terminal.jobs
            action = journal.get("action", action_id, required=True)
            self.assertEqual((action.data["state"], action.data["attempts"]), ("finished", 1))
            output, = [row for row in self.native.rows("shell-output") if row.get("run_id") == terminal.run]
            self.clock.advance(10)
            with self.open() as runtime:
                self.assertEqual(item(runtime, registered[label])["status"], "pending")
                observed = runtime.probe(f"{label}.json", "novelty", refs=(output["step_id"],))
                settled = result(runtime, registered[label])
                self.assertEqual(settled["evidence"], [observed])
                self.assertEqual(settled["actual"], "yes" if readings[label] == NOVEL else "no")
                readback = monotonic_ns()
                self.clock.advance(5001)
                runtime.tick()
                missed = result(runtime, registered[other])
                self.assertEqual((missed["status"], missed["actual"]), ("expired_unobserved", None))
            journal.refresh()
            self.assertEqual(replay(self.control).checksum(), journal.checksum())
            self.assertEqual(len(provider.calls), 1)
            self.assertFalse(gate.ledger.pending())
            if strategy == "fixed_priority":
                self.assertEqual(label, "comparison")
            record.update(selected=label, utility=int(settled["actual"] == "yes"), snapshot=snapshot,
                          election=selected.ref, ranked=election, observation=observed, result=settled["id"],
                          action=action.ref, request=terminal.units[0], provider_calls=len(provider.calls),
                          archived_at=archived_at, missing=missed["status"], elapsed_action_ms=(finished-started)/1e6,
                          elapsed_readback_ms=(readback-started)/1e6, cold_replay=True)

        def clock_seconds():
            return self.clock() / 1000

        config = settings()
        config["scheduling"] = replace(config["scheduling"], h02_dynamics=strategy != "h02_off")
        self.drive(run, journal=Journal(self.control, clock=self.clock, monotonic=clock_seconds),
                   clock=dict(now=self.clock, monotonic=clock_seconds), duration=600000, **config)
        return record


class NativeAblations(unittest.TestCase):
    def world(self, world):
        strategies = ("candidate",) if os.environ.get("PISCES_AE_C_PUBLIC_BASE") else STRATEGIES
        for strategy in strategies:
            with self.subTest(strategy=strategy):
                case = Arm()
                case.setUp()
                try:
                    record = case.execute(world, strategy)
                finally:
                    case.doCleanups()
                if os.environ.get("PISCES_AE_C_PUBLIC_BASE"):
                    record["strategy"] = "public_base"
                if path := os.environ.get("PISCES_AE_C_ABLATION_EVIDENCE"):
                    with Path(path).open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(record, sort_keys=True) + "\n")

    def test_aligned(self):
        self.world("aligned")

    def test_reversed(self):
        self.world("reversed")

    def test_both(self):
        self.world("both")

    def test_neither(self):
        self.world("neither")
