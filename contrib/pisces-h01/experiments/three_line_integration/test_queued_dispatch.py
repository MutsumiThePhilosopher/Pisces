"""Verify local effects and cold receipts across four observation revision timings."""

import asyncio
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import replace
import json
import os
from pathlib import Path
from shlex import quote
from threading import Event
from unittest.mock import patch

from continuity_fixture import AsyncCase, invoke
from test_common_intention import opts
from test_managed_native import bash, until
from test_workspace import continuity

from pisces_h01 import events
from pisces_h01.codec import canonical
from pisces_h01.continuity.inbox import Observation, stream_fence
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.threads import Threads


class QueuedDispatch(AsyncCase):
    @asynccontextmanager
    async def revision_window(self, gate, observation, mode):
        journal = gate.j
        edit = replace(observation, revision=2, phase="edited", content="Gauge east")
        started_append = mode == "started_cancel"
        tasks = []
        if started_append:
            started, release = Event(), Event()
            append = gate.inbox._append

            def hold_append(*args):
                started.set()
                if not release.wait(30):
                    raise TimeoutError("Fixture did not release the append")
                return append(*args)

            with patch.object(gate.inbox, "_append", hold_append):
                task = asyncio.create_task(gate.inbox.receive(edit))
                try:
                    await until(started.is_set)
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                    yield edit
                finally:
                    release.set()
                    await asyncio.gather(task, return_exceptions=True)
                    await until(lambda: journal.get("inbox", edit.id) is not None)
            return

        try:
            async with gate.inbox.lock:
                tasks.append(asyncio.create_task(gate.inbox.receive(edit)))
                if mode == "queued_cancel":
                    tasks.append(asyncio.create_task(gate.inbox.receive(replace(edit, revision=3))))
                resource = stream_fence(edit.stream)
                await until(lambda: gate.inbox.deps.pending.get(resource) == len(tasks))
                if mode == "queued_cancel":
                    for task in tasks:
                        task.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await task
                yield edit
        finally:
            if tasks:
                await asyncio.gather(*tasks, return_exceptions=mode == "queued_cancel")

    def exercise(self, mode):
        allowed = mode in ("unrelated", "queued_cancel")
        output = self.native.work / self.control.cfg["probe_dir"] / "dispatch.json"
        output.parent.mkdir()
        record = dict(mode=mode)

        async def run(journal, subject, gate, provider):
            other = Threads(journal).open("Independent station")
            primary = Observation("synthetic.station.reading", "primary", 1, journal.clock(),
                                  "Gauge west", "synthetic", threads=(subject,), coverage="covered")
            unrelated = replace(primary, segment="unrelated", threads=(other,))
            await gate.inbox.receive(unrelated)
            await gate.inbox.receive(primary)
            # Present the primary delta once. The actual dispatch draws on the shared board.
            self.assertTrue((await gate.submit(invoke(subject, preferred_backend="codex"))).usable)
            source = journal.get("inbox", primary.id, required=True)
            draft_ready, publish = asyncio.Event(), asyncio.Event()
            captured = {}

            async def respond(packet, _activity, wire):
                view = continuity(wire)
                self.assertFalse(view["deltas"])
                card, = [item for item in view["image_workspace"] if item["kind"] == "observation"
                         and item["body"]["source_refs"] == [source.ref]]
                value = card["body"]["content"].split()[-1]
                self.assertEqual(value, "west")
                captured.update(packet.envelope)
                draft_ready.set()
                await publish.wait()
                path = quote(str(output.relative_to(self.native.work)))
                return bash(f"printf %s {quote(canonical(dict(direction=value)))} > {path}\n"
                            "FINAL='Recorded gauge direction.'")

            provider.respond = respond
            async with Host(gate, self.native) as host:
                dispatch = asyncio.create_task(host.step(subject))
                try:
                    await asyncio.wait_for(draft_ready.wait(), timeout=20)
                    self.assertTrue(gate.valid(captured, allow_pending=True))
                    target = unrelated if mode == "unrelated" else primary
                    async with self.revision_window(gate, target, mode) as edit:
                        self.assertIsNone(journal.get("inbox", edit.id))
                        record["valid_during_window"] = gate.valid(captured, allow_pending=True)
                        publish.set()
                        sent = await asyncio.wait_for(asyncio.shield(dispatch), timeout=24)
                        self.assertIsNone(journal.get("inbox", edit.id))
                        action_rows = [row for row in journal.items("action").values()
                                       if row.data["request"] == captured["request"]]
                        record["action_states"] = dict(Counter(row.data["state"] for row in action_rows))
                        record["effect_receipts"] = sum(len(row.data["effects"]) for row in action_rows
                                                       if row.data["state"] == "finished")
                        origins = [row["step_id"] for row in self.native.rows("shell-output")
                                   if row.get("run_id") == sent.run] if sent.jobs else [sent.run]
                        origin, = origins
                        with self.open() as runtime:
                            ref = runtime.probe(output.name, "direction", refs=(origin,))
                            receipt = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
                        self.assertEqual((receipt["producer"], receipt["payload"]["matcher"],
                                          receipt["payload"]["covered"], receipt["causal_refs"]),
                                         ("observer", "file/v1", True, [origin]))
                        detail = receipt["payload"]["detail"]
                        record.update(exists=detail["exists"], value=detail.get("value"),
                                      readback=ref, effect_origin=origin, observation=source.ref)
                finally:
                    publish.set()
                    await asyncio.gather(dispatch, return_exceptions=True)

            restored = replay(self.control)
            self.assertEqual(restored.checksum(), journal.checksum())
            self.assertFalse(gate.ledger.pending())
            record.update(cold_replay=True, revision_committed=journal.get("inbox", edit.id) is not None)

        self.drive(run, rounds=2, **opts())
        if out := os.environ.get("PISCES_QUEUED_DISPATCH_EVIDENCE"):
            with Path(out).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
        self.assertEqual(record["revision_committed"], mode != "queued_cancel")
        self.assertEqual((record["exists"], record["value"], record["effect_receipts"]),
                         (allowed, "west" if allowed else None, int(allowed)))
        self.assertEqual(record["valid_during_window"], allowed)

    def test_related_edit_waiting_for_append_blocks_old_dispatch(self):
        self.exercise("related")

    def test_unrelated_edit_waiting_for_append_allows_dispatch(self):
        self.exercise("unrelated")

    def test_cancelling_both_waiters_restores_one_valid_dispatch(self):
        self.exercise("queued_cancel")

    def test_cancelling_await_on_started_append_blocks_old_dispatch(self):
        self.exercise("started_cancel")
