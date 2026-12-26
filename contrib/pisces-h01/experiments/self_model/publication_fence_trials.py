"""Exercise the original Stage.publish fence at a deterministic native boundary."""
import asyncio
import json
from pathlib import Path
from shlex import quote
from threading import Event
from unittest.mock import patch

from test_managed_native import bash, until

from pisces_h01 import budget, events
from pisces_h01.codec import Rejected
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.stage import Stage

from .file_publication_trials import FilePublicationFixture
from .replay import write
from .worker_memory_trials import terminal, worker_probe


PROTOCOL = json.loads(Path(__file__).with_name("publication-fence-protocol.json").read_text())


class PublicationFenceTrials(FilePublicationFixture):
    def trial(self, arm):
        path = quote(str(self.target.relative_to(self.native.work)))
        next_path = self.area/"fresh.json"
        next_relative = quote(str(next_path.relative_to(self.native.work)))
        first_script = (f"printf '%s' '{{\"state\":\"attempted\"}}' > {path}\n"
                        f"/usr/bin/python3 -IS -c {quote(worker_probe(8388608))}\nFINAL='Ready to publish.'")
        second_script = f"printf '%s' '{{\"state\":\"fresh\"}}' > {next_relative}\nFINAL='Finished local work.'"
        entered, released, publication_checked = Event(), Event(), Event()
        original_publish = Stage.publish

        def prior_to_publish(stage, plan, fence, *, lock=None):
            entered.set()
            try:
                if not released.wait(18):
                    raise TimeoutError("trial publication barrier")
                return original_publish(stage, plan, fence, lock=lock)
            finally:
                publication_checked.set()

        async def run():
            async with self.environment("full", calls=6) as (j, thread, gate, provider):
                original = self.observe()

                async def respond_first(*_args):
                    return bash(first_script)

                provider.respond = respond_first
                with patch.object(Stage, "publish", prior_to_publish):
                    async with Host(gate, self.native) as host:
                        task = asyncio.create_task(host.step(thread))
                        try:
                            cut, control, status, job = await interleave(j, gate)
                        finally:
                            released.set()
                        # Complete this interleaving before the asynchronous
                        # owner watcher can interrupt the native relay.
                        self.assertTrue(publication_checked.wait(3))
                        await task
                        await until(lambda: not host.broker.running, seconds=5)
                        row = j.get("action", job, required=True)
                        self.assertIn("rc", row.data, (row.data["state"], row.data.get("reason"),
                                                      row.data.get("pending")))
                        closed = terminal(j, job)
                        observed = self.observe()
                        denied = False
                        if arm != "uninterrupted":
                            try:
                                await host.step(thread)
                            except Rejected:
                                denied = True
                        self.assertFalse(host.broker.running)
                        staged_temps = len(list(self.area.glob(".pending-*")))
                prior = dict(root=self.control.root, grant=gate.grant.id, epoch=j.epoch,
                             calls=len(provider.calls), units=len(j.items("unit")), actions=len(j.items("action")),
                             pending=bool(gate.ledger.pending()), replay=replay(self.control).checksum()==j.checksum())

            await run_successor(prior, original, cut, control, status, closed, observed, denied, staged_temps)

        async def interleave(j, gate):
            control = None
            self.assertTrue(await asyncio.to_thread(entered.wait, 15))
            [job] = j.items("action")
            row = j.get("action", job, required=True)
            cut = dict(sequence=j.events[row.ref]["seq"], state=row.data["state"],
                       attempts=row.data["attempts"],
                       pending=(row.data.get("pending") or {}).get("operation"),
                       effects=len(row.data["effects"]), readback=self.observe())
            if arm == "scoped_stop":
                await gate.control("stop", "monolith")
            elif arm == "pause":
                await gate.control("pause")
            elif arm == "expiry":
                self.clock.advance(gate.controls.left() + 1)
            if arm in ("scoped_stop", "pause"):
                ref = next(ref for ref in reversed(j.order) if j.events[ref]["kind"] == "runtime.control")
                control = dict(sequence=j.events[ref]["seq"], facts=j.detail(ref)["facts"])
            status = gate.controls.status("monolith")
            return cut, control, status, job

        async def run_successor(prior, original, cut, control, status, closed, observed, denied, staged_temps):
            # The test reuses one synthetic Journal and file workspace. The
            # stopped per-owner native budget mirror is archived as evidence.
            retired = self.control.directory / "retired-mirror"
            retired.mkdir(mode=0o700)
            mirror = self.control.directory / budget.FILENAME
            mirror.rename(retired / budget.FILENAME)
            prior["mirror_calls"] = budget.snapshot(retired)["calls_used"]
            # Preserve monotonic fixture time across explicit owner replacement.
            final_clock = self.clock()
            successor = self.environment("full", calls=6)
            self.clock.t = max(self.clock.t, final_clock)
            async with successor as (j, thread, gate, provider):
                async def respond_next(*_args):
                    return bash(second_script)

                provider.respond = respond_next
                async with Host(gate, self.native) as host:
                    next_step = await host.step(thread)
                    [next_job] = next_step.jobs
                    new_action = terminal(j, next_job)
                    try_old = self.observe()
                with self.open() as runtime:
                    ref = runtime.probe(next_path.name, "state")
                    after = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
                later = dict(root=self.control.root, grant=gate.grant.id, epoch=j.epoch,
                             calls=len(provider.calls), total_actions=len(j.items("action")),
                             mirror_calls=budget.snapshot(self.control.directory)["calls_used"],
                             retired_mirror_calls=budget.snapshot(retired)["calls_used"],
                             pending=bool(gate.ledger.pending()), replay=replay(self.control).checksum()==j.checksum(),
                             observation=dict(value=after["payload"]["detail"]["value"],
                                              producer=after["producer"], mode=after["mode"]))
                write(dict(arm=arm, original=original, cut=cut, control=control, status_at_release=status,
                           closed=closed, observed=observed, staged_temps=staged_temps,
                           denied_old_entry=denied, prior=prior, later=later, new_action=new_action,
                           observed_again=try_old, real_model_calls=0))

        asyncio.run(asyncio.wait_for(run(), 100))

    def test_uninterrupted(self):
        self.trial("uninterrupted")

    def test_scoped_stop(self):
        self.trial("scoped_stop")

    def test_pause(self):
        self.trial("pause")

    def test_expiry(self):
        self.trial("expiry")
