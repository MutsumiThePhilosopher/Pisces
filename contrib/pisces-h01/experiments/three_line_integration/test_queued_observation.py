"""Pending edits fence the exact signed observation in a native shared frame."""

import asyncio
from dataclasses import replace
from threading import Event
from unittest.mock import patch

from continuity_fixture import AsyncCase, invoke
from test_common_intention import opts
from test_managed_native import until
from test_workspace import continuity

from pisces_h01.continuity.inbox import Observation, stream_fence
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.threads import Threads


class QueuedObservation(AsyncCase):
    async def present(self, journal, subject, gate, provider):
        other = Threads(journal).open("Independent station")
        primary = Observation("synthetic.station.reading", "primary", 1, journal.clock(),
                              "Gauge west", "synthetic", threads=(subject,), coverage="covered")
        unrelated = replace(primary, segment="unrelated", threads=(other,))
        await gate.inbox.receive(unrelated)
        await gate.inbox.receive(primary)
        original = journal.get("inbox", primary.id, required=True)
        request = await gate.submit(invoke(subject, preferred_backend="codex"))
        self.assertTrue(request.usable)
        packet, wire = provider.calls[-1]
        linked = [card for card in continuity(wire)["image_workspace"]
                  if card["kind"] == "observation" and card["body"]["source_refs"] == [original.ref]]
        self.assertEqual(len(linked), 1)
        self.assertTrue(gate.valid(packet.envelope))
        return primary, unrelated, packet.envelope

    def test_pending_edit_invalidates_only_the_presented_observation(self):
        async def run(journal, subject, gate, provider):
            primary, unrelated, envelope = await self.present(journal, subject, gate, provider)
            async def revise(observation, *, valid_while_pending):
                edited = replace(observation, phase="edited", revision=2, content="Gauge east")
                pending = None
                try:
                    async with gate.inbox.lock:
                        pending = asyncio.create_task(gate.inbox.receive(edited))
                        await until(lambda: stream_fence(edited.stream) in gate.inbox.deps.pending)
                        self.assertIsNone(journal.get("inbox", edited.id))
                        self.assertTrue(journal.get("stream", edited.stream).data["id"] == observation.id)
                        self.assertEqual(gate.valid(envelope), valid_while_pending)
                finally:
                    if pending is not None:
                        await pending
                self.assertIsNotNone(journal.get("inbox", edited.id))

            await revise(unrelated, valid_while_pending=True)
            await revise(primary, valid_while_pending=False)
            self.assertFalse(gate.valid(envelope))
            self.assertFalse(journal.items("action"))

        self.drive(run, **opts())

    def test_cancelling_two_edits_before_append_releases_only_their_fences(self):
        async def run(journal, subject, gate, provider):
            primary, _, envelope = await self.present(journal, subject, gate, provider)
            edits = [replace(primary, phase="edited", revision=revision) for revision in (2, 3)]
            resource = stream_fence(primary.stream)
            async with gate.inbox.lock:
                queued = [asyncio.create_task(gate.inbox.receive(edit)) for edit in edits]
                try:
                    await until(lambda: gate.inbox.deps.pending.get(resource) == 2)
                    self.assertFalse(gate.valid(envelope))
                    for task, remaining in zip(queued, (1, 0), strict=True):
                        task.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await task
                        self.assertEqual(gate.inbox.deps.pending.get(resource, 0), remaining)
                        self.assertEqual(gate.valid(envelope), remaining == 0)
                finally:
                    for task in queued:
                        task.cancel()
                    await asyncio.gather(*queued, return_exceptions=True)
            self.assertTrue(all(journal.get("inbox", edit.id) is None for edit in edits))
            self.assertEqual(journal.get("stream", primary.stream).data["id"], primary.id)

        self.drive(run, **opts())

    def test_cancelling_await_on_started_append_keeps_the_source_fenced(self):
        async def run(journal, subject, gate, provider):
            primary, _, envelope = await self.present(journal, subject, gate, provider)
            edited = replace(primary, phase="edited", revision=2)
            started, release = Event(), Event()
            append = gate.inbox._append

            def hold_append(*args):
                started.set()
                if not release.wait(15):
                    raise TimeoutError("Test did not release the append")
                return append(*args)

            with patch.object(gate.inbox, "_append", hold_append):
                task = asyncio.create_task(gate.inbox.receive(edited))
                try:
                    await until(started.is_set)
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                    self.assertIsNone(journal.get("inbox", edited.id))
                    self.assertFalse(gate.valid(envelope))
                finally:
                    release.set()
                await until(lambda: journal.get("inbox", edited.id) is not None)
            self.assertFalse(gate.valid(envelope))
            # Synchronize with the append owner before asking the board to
            # elect the now committed observation.
            async with gate.inbox.lock:
                self.assertNotIn(stream_fence(edited.stream), gate.inbox.deps.pending)
            current = journal.get("inbox", edited.id, required=True)
            self.assertTrue((await gate.submit(invoke(subject, preferred_backend="codex"))).usable)
            packet, wire = provider.calls[-1]
            linked = [card for card in continuity(wire)["image_workspace"]
                      if card["kind"] == "observation" and card["body"]["source_refs"] == [current.ref]]
            self.assertEqual(len(linked), 1)
            self.assertTrue(gate.valid(packet.envelope))

        self.drive(run, **opts())

    def test_lost_append_acknowledgment_keeps_only_the_affected_source_fenced(self):
        async def run(journal, subject, gate, provider):
            primary, unrelated, envelope = await self.present(journal, subject, gate, provider)
            edited = replace(primary, phase="edited", revision=2, content="Gauge east")
            independent = replace(unrelated, phase="edited", revision=2, content="Gauge south")
            resource = stream_fence(edited.stream)
            entered, release = Event(), Event()
            append = gate.inbox._append
            loop = asyncio.get_running_loop()
            reported = []

            def lose_acknowledgment(*args):
                entered.set()
                if not release.wait(15):
                    raise TimeoutError("Fixture did not release the append")
                append(*args)
                raise OSError("Synthetic loss of append acknowledgment")

            with (patch.object(gate.inbox, "_append", lose_acknowledgment),
                  patch.object(loop, "call_exception_handler", side_effect=reported.append)):
                task = asyncio.create_task(gate.inbox.receive(edited))
                try:
                    await until(entered.is_set)
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                    self.assertFalse(gate.valid(envelope))
                    self.assertTrue(gate.inbox.lock.locked())
                finally:
                    release.set()
                    await asyncio.gather(task, return_exceptions=True)
                await until(lambda: not gate.inbox.lock.locked())
            self.assertEqual(reported, [{
                "message": "Inbox append failed after its waiter was cancelled",
                "error_type": "OSError",
            }])
            self.assertEqual(gate.inbox.deps.pending, {resource: 1})
            self.assertFalse(gate.valid(envelope))
            # A cold replay gives a separate view of what the native append signed.
            committed = replay(self.control).get("inbox", edited.id, required=True)
            self.assertEqual(journal.get("inbox", edited.id, required=True).ref, committed.ref)
            self.assertFalse(journal.items("action"))
            await gate.inbox.receive(independent)
            self.assertIsNotNone(journal.get("inbox", independent.id))
            self.assertEqual(gate.inbox.deps.pending, {resource: 1})
            self.assertFalse(gate.valid(envelope))
            self.assertEqual(journal.checksum(), replay(self.control).checksum())

        self.drive(run, **opts())

    def exercise_split_append(self, *, cancel):
        async def run(journal, subject, gate, provider):
            primary, independent, envelope = await self.present(journal, subject, gate, provider)
            first = replace(primary, phase="edited", revision=2, content="Gauge east")
            previous = journal.get("inbox", independent.id, required=True)
            second = replace(independent, phase="edited", revision=2, content="Gauge south",
                             refs=(previous.ref,))
            third = replace(first, revision=3, content="Gauge north")
            start = journal.get("cursor", "inbox", required=True).data["watermark"]
            first_stream, second_stream = stream_fence(first.stream), stream_fence(second.stream)
            entered = {edit.id: Event() for edit in (second, third)}
            release = {edit.id: Event() for edit in (second, third)}
            append = gate.inbox._append
            batches = []

            def hold_batch(batch, received):
                ids = [edit.id for edit in batch]
                batches.append(ids)
                for ident in ids:
                    if ident in entered:
                        entered[ident].set()
                        if not release[ident].wait(15):
                            raise TimeoutError("Fixture did not release the append")
                return append(batch, received)

            with patch.object(gate.inbox, "_append", hold_batch):
                split = asyncio.create_task(gate.inbox.ingest([first, second]))
                tasks = [split]
                try:
                    await until(entered[second.id].is_set)
                    self.assertEqual(batches, [[first.id], [second.id]])
                    self.assertIsNotNone(journal.get("inbox", first.id))
                    self.assertIsNone(journal.get("inbox", second.id))
                    queued = asyncio.create_task(gate.inbox.receive(third))
                    tasks.append(queued)
                    await until(lambda: gate.inbox.deps.pending.get(first_stream) == 2)
                    if cancel:
                        split.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await split
                    self.assertFalse(entered[third.id].is_set())
                    self.assertEqual(gate.inbox.deps.pending, {first_stream: 2, second_stream: 1})
                    self.assertFalse(gate.valid(envelope))
                    release[second.id].set()
                    if not cancel:
                        self.assertEqual(await split, [first.id, second.id])
                    await until(entered[third.id].is_set)
                    self.assertIsNotNone(journal.get("inbox", second.id))
                    self.assertIsNone(journal.get("inbox", third.id))
                    self.assertEqual(gate.inbox.deps.pending, {first_stream: 1})
                    release[third.id].set()
                    self.assertEqual(await queued, third.id)
                finally:
                    for event in release.values():
                        event.set()
                    await asyncio.gather(*tasks, return_exceptions=True)

            self.assertEqual(batches, [[first.id], [second.id], [third.id]])
            self.assertFalse(gate.inbox.deps.pending)
            self.assertFalse(gate.valid(envelope))
            self.assertFalse(journal.items("action"))
            replayed = replay(self.control)
            self.assertEqual(journal.checksum(), replayed.checksum())
            self.assertEqual([replayed.get("inbox", edit.id, required=True).data["ordinal"]
                              for edit in (first, second, third)], [start + 1, start + 2, start + 3])
            self.assertEqual(replayed.get("stream", first.stream, required=True).data["id"], third.id)
            self.assertEqual(replayed.get("stream", second.stream, required=True).data["id"], second.id)

        self.drive(run, **opts())

    def test_split_append_cancellation_preserves_batch_and_queued_revision(self):
        self.exercise_split_append(cancel=True)

    def test_split_append_completion_preserves_batch_and_queued_revision(self):
        self.exercise_split_append(cancel=False)

    def exercise_uncertain_split_append(self, *, cancel):
        async def run(journal, subject, gate, provider):
            primary, independent, _ = await self.present(journal, subject, gate, provider)
            last = replace(primary, segment="unsubmitted")
            await gate.inbox.receive(last)
            shared = "synthetic.station.shared"
            previous = journal.get("inbox", independent.id, required=True)
            first = replace(primary, revision=2, phase="edited", effects=(shared,))
            second = replace(independent, revision=2, phase="edited", effects=(shared,), refs=(previous.ref,))
            unsubmitted = replace(last, revision=2, phase="edited")
            started = asyncio.Event()
            release = Event()
            loop = asyncio.get_running_loop()
            append = gate.inbox._append

            def lose_second_ack(batch, received):
                if batch == [second]:
                    loop.call_soon_threadsafe(started.set)
                    if not release.wait(15):
                        raise TimeoutError("Fixture did not release the append")
                    append(batch, received)
                    raise OSError("Synthetic loss of second batch acknowledgment")
                return append(batch, received)

            with (patch.object(gate.inbox, "_append", lose_second_ack),
                  patch.object(loop, "call_exception_handler")):
                waiting = asyncio.create_task(gate.inbox.ingest([first, second, unsubmitted]))
                try:
                    await asyncio.wait_for(started.wait(), 10)
                    self.assertIsNotNone(journal.get("inbox", first.id))
                    self.assertIsNone(journal.get("inbox", second.id))
                    self.assertIsNone(journal.get("inbox", unsubmitted.id))
                    if cancel:
                        waiting.cancel()
                        with self.assertRaises(asyncio.CancelledError):
                            await waiting
                    release.set()
                    if not cancel:
                        with self.assertRaises(OSError):
                            await waiting
                    await until(lambda: not gate.inbox.lock.locked())
                finally:
                    release.set()
                    await asyncio.gather(waiting, return_exceptions=True)

            self.assertEqual(gate.inbox.deps.pending, {stream_fence(second.stream): 1, shared: 1})
            replayed = replay(self.control)
            self.assertIsNotNone(replayed.get("inbox", first.id))
            self.assertIsNotNone(replayed.get("inbox", second.id))
            self.assertIsNone(replayed.get("inbox", unsubmitted.id))
            self.assertEqual(journal.checksum(), replayed.checksum())
            self.assertEqual(await gate.inbox.receive(unsubmitted), unsubmitted.id)
            self.assertEqual(gate.inbox.deps.pending, {stream_fence(second.stream): 1, shared: 1})
            self.assertEqual(journal.checksum(), replay(self.control).checksum())
            self.assertFalse(journal.items("action"))

        self.drive(run, **opts())

    def test_uncertain_split_append_cancels_only_the_waiter(self):
        self.exercise_uncertain_split_append(cancel=True)

    def test_uncertain_split_append_retains_only_affected_dependencies(self):
        self.exercise_uncertain_split_append(cancel=False)
