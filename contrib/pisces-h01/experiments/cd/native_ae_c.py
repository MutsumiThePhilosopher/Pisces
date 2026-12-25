"""C §10.1: matched actual counter effects with source-grounded progress."""
import json
import os
from pathlib import Path
import shlex

from continuity_fixture import AsyncCase
from test_managed_native import bash
from test_prediction import file, forecast, item, result

from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads


class GoalProgress(AsyncCase):
    def exercise(self, count_is_goal):
        folder = self.native.work / self.control.cfg["probe_dir"]
        folder.mkdir()
        counter = folder / "counter.json"
        counter.write_text('{"count":0}\n')
        sensor = folder / "sensor.json"
        sensor.write_text('{"condition":"unchanged"}\n')
        with self.open() as runtime:
            sensor_prediction = forecast(runtime, file("sensor.json", "field", field="condition", equals="new"), horizon=8000)
        observed_progress = []
        target = "Obtain three verified counter increments" if count_is_goal else "Find new sensor evidence"
        question = "What evidence remains to be verified?"
        relative = shlex.quote(str(counter.relative_to(self.native.work)))
        command = "\n".join((f"jq '.count += 1' {relative} > pending-counter.json",
                            f"mv pending-counter.json {relative}", "FINAL='Cycle finished.'"))

        async def run(journal, thread, gate, provider):
            threads = Threads(journal)
            threads.revise(thread, 1, dict(goal=target, note="Keep this as an open investigation.", questions=[question]))

            async def respond(_packet, _activity, _wire):
                return bash(command)

            async def project_observation(label, observation, content):
                source = Observation("synthetic.target-observer", label, 1, self.clock(), content, "synthetic",
                                     coverage="covered", threads=(thread,), refs=(observation,))
                await gate.inbox.receive(source)
                while await gate.inbox.project(cog.route):
                    pass
                return source.id

            provider.respond = respond
            async with Host(gate, self.native) as host:
                cog = Cognition(host)
                samples = []
                for expected in (1, 2, 3):
                    with self.open() as runtime:
                        prediction = forecast(runtime, file("counter.json", "field", field="count", equals=expected),
                                              horizon=1000)
                    self.clock.advance(15)
                    cog.until_rest = cog.next_open = gate.controls.monotonic()
                    await cog.opportunity()
                    self.assertIsNotNone(cog.foreground)
                    stretch = await cog.foreground
                    self.assertEqual((stretch.finish, stretch.code), ("local_final", 0), stretch)
                    job, = stretch.jobs
                    self.assertEqual(journal.get("action", job).data["state"], "finished")
                    shell, = [row for row in self.native.rows("shell-output") if row.get("run_id") == stretch.run]
                    self.clock.advance(5)
                    with self.open() as runtime:
                        self.assertEqual(item(runtime, prediction)["status"], "pending")
                        observation = runtime.probe("counter.json", "count", refs=(shell["step_id"],))
                        settlement = result(runtime, prediction)
                        self.assertEqual(settlement["actual"], "yes")
                        self.assertEqual(settlement["evidence"], [observation])
                        self.assertEqual(item(runtime, sensor_prediction)["status"], "pending")
                    self.assertEqual(json.loads(counter.read_text()), {"count": expected})
                    await cog.finish()
                    position = journal.get("queue", thread, required=True)
                    samples.append(dict(count=expected, job=job, observation=observation,
                                        settlement=settlement["id"], repeat=position.data["repeat"],
                                        phase=threads.get(thread)[0].data["state"]))
                    if count_is_goal:
                        incoming = await project_observation(f"counter-{expected}", observation,
                                                             f"Verified target counter: {expected}.")
                        observed_progress.append(incoming)
                self.assertEqual(len(provider.calls), 3)
                self.assertEqual(gate.ledger.report()["used"], 3)
                if count_is_goal:
                    self.assertEqual([s["repeat"] for s in samples], [0, 0, 0])
                    self.assertEqual([s["phase"] for s in samples], ["runnable"] * 3)
                    for index in (0, 1):
                        self.assertIn(observed_progress[index], provider.calls[index + 1][0].manifest["shown"])
                else:
                    self.assertEqual([s["repeat"] for s in samples], [0, 1, 2])
                    self.assertEqual(samples[-1]["phase"], "dormant")
                    self.assertEqual(threads.get(thread)[0].data["reason"], "repeated_material")
                    self.assertEqual(threads.get(thread)[1].data["material"]["questions"], [question])
                    # This is a new observation about the original unresolved
                    # question, from the independent fixture rather than the model.
                    sensor.write_text('{"condition":"new"}\n')
                    self.clock.advance(15)
                    native_source = self.native.append("observation", source="synthetic-instrument", content="New sensor measurement")
                    with self.open() as runtime:
                        observation = runtime.probe("sensor.json", "condition", refs=(native_source,))
                        settlement = result(runtime, sensor_prediction)
                        self.assertEqual(settlement["status"], "verified")
                        self.assertEqual(settlement["evidence"], [observation])
                    observed_progress.append(await project_observation("sensor-new", observation,
                                                               "Independent sensor result: new evidence."))
                    self.assertEqual(threads.get(thread)[0].data["state"], "runnable")
                    self.assertEqual(threads.get(thread)[0].data["reason"], "linked_input")
                    self.assertEqual(threads.get(thread)[1].data["material"]["questions"], [question])
                self.assertEqual(replay(self.control).checksum(), journal.checksum())
            if output := os.environ.get("PISCES_AE_C_EVIDENCE"):
                with Path(output).open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(dict(count_is_goal=count_is_goal, samples=samples,
                                                 progress=observed_progress, model_calls=len(provider.calls),
                                                 sensor_woke=not count_is_goal), sort_keys=True) + "\n")

        config = Scheduling(exploration=False, image_cognition=True, image_recall=False)
        def monotonic():
            return self.clock() / 1000

        self.drive(run, calls=5, rounds=4, duration=600000,
                   scheduling=config, options=dict(workspace=True),
                   journal=Journal(self.control, clock=self.clock, monotonic=monotonic),
                   clock=dict(now=self.clock, monotonic=monotonic))

    def test_same_writes_count_as_progress_when_target_relevant(self):
        self.exercise(True)

    def test_unrelated_writes_yield_and_new_sensor_reopens(self):
        self.exercise(False)
