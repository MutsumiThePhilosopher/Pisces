"""Check scheduler wakeups against the identity and contents of signed measurements."""
from dataclasses import replace
import json
import os
from pathlib import Path
from shlex import quote
from time import monotonic_ns

from continuity_fixture import AsyncCase
from pisces_h01 import events
from pisces_h01.codec import canonical
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from test_managed_native import bash
from test_prediction import file, forecast, result
from test_workspace import continuity


REPEATED = ("identical_record", "same_stream_old_receipt", "new_stream_old_receipt", "fresh_equal")
NOVEL = ("changed_value", "restored_coverage", "counterexample", "second_sensor")
QUESTION = "Do the route and the two independent gauges give new evidence?"
SOURCE = "synthetic.gauge"


class WakeIdentity(AsyncCase):
    def case(self, scenario):
        folder = self.native.work / self.control.cfg["probe_dir"]
        folder.mkdir()
        counter = folder / "counter.json"
        sensor = folder / "route.json"
        alternate = folder / "alternate.json"
        decision = folder / "wake-review.json"
        counter.write_text('{"count":0}\n')
        if scenario != "restored_coverage":
            sensor.write_text('{"state":"west"}\n')
        alternate.write_text('{"state":"west"}\n')
        relative_count = quote(str(counter.relative_to(self.native.work)))
        relative_decision = quote(str(decision.relative_to(self.native.work)))
        observations = []

        def independent_read(path, field, refs=()):
            with self.open() as runtime:
                ref = runtime.probe(path.name, field, refs=refs)
                event = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
            data = event["payload"]
            observations.append(dict(ref=ref, path=path.name, value=data["detail"].get("value"),
                                     exists=data["detail"].get("exists"), covered=data["covered"]))
            return observations[-1]

        async def run(journal, thread, gate, provider):
            threads = Threads(journal)
            threads.revise(thread, 1, dict(goal="Check both gauges for a route change", questions=[QUESTION]))
            initial_read = independent_read(sensor, "state")
            initial = Observation(SOURCE, "route", 1, self.clock(), canonical(initial_read), "synthetic",
                                  coverage="covered" if initial_read["exists"] else "missing",
                                  threads=(thread,), refs=(initial_read["ref"],))
            await gate.inbox.receive(initial)

            async def count(_packet, _activity, _wire):
                return bash(f"jq '.count += 1' {relative_count} > counter-next.json\n"
                            f"mv counter-next.json {relative_count}\nFINAL='Checked the counter.'")

            provider.respond = count
            async with Host(gate, self.native) as host:
                cog = Cognition(host)
                host.authorize = cog.authorize
                while await gate.inbox.project(cog.route):
                    pass

                async def next_round():
                    self.clock.advance(10)
                    cog.until_rest = cog.next_open = gate.controls.monotonic()
                    await cog.opportunity()
                    self.assertIsNotNone(cog.foreground)
                    stretch = await cog.foreground
                    await cog.finish()
                    self.assertEqual((stretch.code, stretch.finish, stretch.errors), (0, "local_final", []))
                    return stretch

                counter_reads, repeats = [], []
                for n in (1, 2, 3):
                    stretch = await next_round()
                    job, = stretch.jobs
                    action = journal.get("action", job, required=True)
                    self.assertEqual((action.data["state"], action.data["attempts"]), ("finished", 1))
                    stdout, = [row for row in self.native.rows("shell-output") if row.get("run_id") == stretch.run]
                    check = independent_read(counter, "count", (stdout["step_id"],))
                    self.assertEqual(check["value"], n)
                    counter_reads.append(check["ref"])
                    repeats.append(journal.get("queue", thread, required=True).data["repeat"])
                self.assertIn(initial.id, provider.calls[0][0].manifest["shown"])
                self.assertEqual(repeats, [0, 1, 2])
                self.assertEqual(threads.get(thread)[0].data["state"], "dormant")
                self.assertEqual(threads.get(thread)[0].data["reason"], "repeated_material")

                self.clock.advance(15)
                reading = initial_read
                update = initial
                prediction, settlement = None, None
                if scenario == "same_stream_old_receipt":
                    update = replace(initial, occurred=self.clock(), revision=2, phase="edited")
                elif scenario == "new_stream_old_receipt":
                    update = replace(initial, occurred=self.clock(), segment="relay")
                elif scenario not in ("identical_record",):
                    target = alternate if scenario == "second_sensor" else sensor
                    if scenario in NOVEL:
                        if scenario == "counterexample":
                            with self.open() as runtime:
                                prediction = forecast(runtime, file(sensor.name, "field", field="state", equals="west"), horizon=1200)
                            self.clock.advance(10)
                        target.write_text('{"state":"east"}\n')
                    reading = independent_read(target, "state")
                    self.assertNotEqual(reading["ref"], initial_read["ref"])
                    if prediction:
                        with self.open() as runtime:
                            settlement = result(runtime, prediction)
                        self.assertEqual((settlement["status"], settlement["evidence"]),
                                         ("contradicted", [reading["ref"]]))
                    update = replace(initial, occurred=self.clock(), revision=1 if scenario == "second_sensor" else 2,
                                     segment="alternate" if scenario == "second_sensor" else "route",
                                     phase="final" if scenario == "second_sensor" else "edited", coverage="covered",
                                     content=canonical(reading), refs=(reading["ref"],))
                before = journal.get("cursor", "routing", required=True).data["through"]
                started = monotonic_ns()
                await gate.inbox.receive(update)
                while await gate.inbox.project(cog.route):
                    pass
                routed = journal.get("cursor", "routing", required=True).data["through"]
                woke = threads.get(thread)[0].data["state"] == "runnable"
                elapsed = (monotonic_ns() - started) / 1e6
                entered, evidence, published, review_ms = [], None, None, None
                if woke:
                    async def review(packet, _activity, wire):
                        candidates = [row for row in continuity(wire)["deltas"] if row["source"] == SOURCE]
                        appeared = [row["id"] for row in candidates]
                        entered.extend(appeared)
                        chosen = next(row for row in candidates if row["id"] == update.id)
                        evidence = json.loads(chosen["content"])
                        published = quote(canonical({"reviewed": evidence["ref"], "value": evidence["value"]}))
                        return bash(f"printf %s {published} > {relative_decision}\nFINAL='Reviewed the new packet.'")

                    provider.respond = review
                    reviewed = await next_round()
                    job, = reviewed.jobs
                    act = journal.get("action", job, required=True)
                    self.assertEqual((act.data["state"],act.data["attempts"]),("finished",1))
                    stdout, = [row for row in self.native.rows("shell-output") if row.get("run_id") == reviewed.run]
                    outcome = independent_read(decision, "reviewed", (stdout["step_id"],))
                    evidence, published = outcome["ref"], act.ref
                    self.assertEqual(outcome["value"], reading["ref"])
                    self.assertEqual(json.loads(decision.read_text())["value"], reading["value"])
                    review_ms = (monotonic_ns() - started) / 1e6
                else:
                    self.assertFalse(decision.exists())
                self.assertEqual(threads.get(thread)[1].data["material"]["questions"], [QUESTION])
                self.assertEqual(len(provider.calls), 3+int(woke))
                journal.refresh()
                self.assertEqual(replay(self.control).checksum(), journal.checksum())
                record = dict(scenario=scenario, expected_wake=scenario in NOVEL, woke=woke, repetition=repeats,
                              initial=initial_read, current=reading, original_inbox=initial.id, updated_inbox=update.id,
                              routing_before=before, routing_after=routed, arrived_to_route_ms=elapsed,
                              review_ms=review_ms, model_calls=len(provider.calls), counter_reads=counter_reads,
                              presented_after_sleep=entered, evidence=evidence, action=published,
                              settlement=settlement["id"] if settlement else None, cold_replay=True)
                if path := os.environ.get("PISCES_AE_C_WAKE_EVIDENCE"):
                    with Path(path).open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(record, sort_keys=True) + "\n")

        def monotonic():
            return self.clock()/1000

        self.drive(run, calls=6, rounds=5, duration=600000, options=dict(workspace=True),
                   scheduling=Scheduling(exploration=False, image_cognition=True, image_recall=False),
                   journal=Journal(self.control, clock=self.clock, monotonic=monotonic),
                   clock=dict(now=self.clock, monotonic=monotonic))

    def pair(self, *scenarios):
        for scenario in scenarios:
            with self.subTest(scenario=scenario):
                test = WakeIdentity()
                test.setUp()
                try:
                    test.case(scenario)
                finally:
                    test.doCleanups()

    def test_exact_and_same_stream(self):
        self.pair(*REPEATED[:2])

    def test_relay_and_equal_readout(self):
        self.pair(*REPEATED[2:])

    def test_change_and_coverage(self):
        self.pair(*NOVEL[:2])

    def test_counterexample_and_second_sensor(self):
        self.pair(*NOVEL[2:])
