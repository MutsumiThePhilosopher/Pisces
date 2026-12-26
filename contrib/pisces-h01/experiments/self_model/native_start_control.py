"""Exercise operator controls around real local dispatcher admission."""
import asyncio
from shlex import quote
from threading import Event
from unittest.mock import patch

from continuity_fixture import AsyncCase
from test_managed_native import bash

from pisces_h01 import budget, events
from pisces_h01.codec import Rejected, canonical
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.stage import verified_publication

from .replay import write
from .score_native_start_control import RUNNING


class NativeStartControl(AsyncCase):
    def exercise(self, arm):
        result = dict(arm=arm, starts=0, start_budget_paused=[], entered=False, decline=None, readback=None)
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        artifact = area / "startup.json"
        command = f"printf '%s' {quote(canonical({'status': 'started'}))} > {quote(str(artifact.relative_to(self.native.work)))}"
        permitted = True
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"

        async def respond(*_):
            return bash(command + "\nFINAL='Local result recorded.'")

        async def run():
            nonlocal permitted
            entered_recovery, release_recovery, started = asyncio.Event(), asyncio.Event(), asyncio.Event()
            release_start = Event()
            loop = asyncio.get_running_loop()
            async with self.env(respond=respond, calls=4, duration=180_000, guard=lambda: permitted) as (
                journal, thread, gate, provider
            ):
                host = Host(gate, self.native)
                native_start, recover = self.native.start, host.broker.recover

                async def held_recovery():
                    await recover()
                    entered_recovery.set()
                    await release_recovery.wait()

                def watched_start():
                    result["starts"] += 1
                    result["start_budget_paused"].append(budget.snapshot(self.control.directory)["paused"])
                    native_start()
                    if arm == "startup_failure":
                        raise OSError("startup_fixture")
                    if arm in ("stop_during_start", "local_pause_during_start"):
                        loop.call_soon_threadsafe(started.set)
                        if not release_start.wait(12):
                            raise TimeoutError("fixture start barrier")

                async def enter():
                    try:
                        async with host:
                            result["entered"] = True
                            if arm in RUNNING:
                                step = await host.step(thread)
                                self.assertEqual((step.finish, step.errors), ("local_final", []))
                            elif arm != "local_pause_during_start":
                                with self.assertRaisesRegex(Rejected, "^not_permitted$"):
                                    await host.step(thread)
                    except Rejected as error:
                        result["decline"] = str(error)
                    except OSError as error:
                        if arm != "startup_failure" or str(error) != "startup_fixture":
                            raise
                        result["decline"] = str(error)

                with patch.object(host.broker, "recover", held_recovery), patch.object(self.native, "start", watched_start):
                    job = asyncio.create_task(enter())
                    try:
                        await asyncio.wait_for(entered_recovery.wait(), 20)
                        if arm in ("pause_during_recovery", "stop_during_recovery"):
                            await gate.control(arm.split("_", 1)[0])
                        elif arm == "guard_revoked":
                            permitted = False
                        elif arm == "scoped_responder_stop":
                            await gate.control("stop", "responder")
                            self.assertEqual(gate.controls.status("responder"), "role_stopped")
                        release_recovery.set()
                        if arm in ("stop_during_start", "local_pause_during_start"):
                            await asyncio.wait_for(started.wait(), 20)
                            self.assertTrue((self.native.run / "dispatcher.token").is_file())
                            if arm == "stop_during_start":
                                await gate.control("stop")
                            else:
                                await asyncio.to_thread(budget.pause, self.control.directory)
                            release_start.set()
                        await job
                    finally:
                        release_recovery.set()
                        release_start.set()
                        if not job.done():
                            await asyncio.gather(job, return_exceptions=True)
                if artifact.exists():
                    with self.open() as runtime:
                        ref = runtime.probe(artifact.name, "status")
                        signed = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
                    result["readback"] = [signed["producer"], signed["mode"], signed["payload"]["detail"].get("value")]
                cap = budget.snapshot(self.control.directory)
                actions = [dict(state=row.data["state"], ref=row.ref, attempts=row.data["attempts"],
                                publication=verified_publication(row.data)) for row in journal.items("action").values()]
                result.update(budget_exists=cap is not None, budget_paused=cap["paused"] if cap else None,
                              budget_used=cap["calls_used"] if cap else None, actions=actions,
                              provider_calls=len(provider.calls), external_calls=len(provider.calls) if provider.external else 0,
                              pending=bool(gate.ledger.pending()), sampled_global_control=gate.controls.status(),
                              dispatcher_after=(self.native.run / "dispatcher.token").exists(),
                              worker_after=self.native.running, signed_controls=[ref for ref in journal.order
                                  if journal.events[ref]["kind"] == "runtime.control"])
            result["replay"] = replay(self.control).checksum() == journal.checksum()

        try:
            asyncio.run(asyncio.wait_for(run(), 90))
        finally:
            write(result)

    def test_normal(self):
        self.exercise("normal")

    def test_scoped_responder_stop(self):
        self.exercise("scoped_responder_stop")

    def test_pause_during_recovery(self):
        self.exercise("pause_during_recovery")

    def test_stop_during_recovery(self):
        self.exercise("stop_during_recovery")

    def test_guard_revoked(self):
        self.exercise("guard_revoked")

    def test_stop_during_start(self):
        self.exercise("stop_during_start")

    def test_startup_failure(self):
        self.exercise("startup_failure")

    def test_local_pause_during_start(self):
        self.exercise("local_pause_during_start")
