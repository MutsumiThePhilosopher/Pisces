"""Native scope, freshness and lifecycle regressions for the restore path."""
from dataclasses import replace
import unittest

from experiments.personal_state import replay as panel
from experiments.personal_state.paired_history.run import Panel
from pisces_h01.codec import Rejected, canonical
from pisces_h01.continuity.care_candidate import candidates, REVIEW_SOURCE
from pisces_h01.continuity.impression_care import FIELDS, ResumeScope, restore
from pisces_h01.continuity.inbox import Observation, stream_fence
from pisces_h01.continuity.personal_state import Channel
from pisces_h01.continuity.threads import Threads

HOUR = 3_600_000


class ResumeTests(Panel):
    def test_blank_identity_requires_receipt(self):
        async def check(j, thread, gate, _provider):
            scope = ResumeScope(thread, panel.SUBJECT, panel.SCOPE,
                                (Channel("main", "biography", "main.biography"),))
            with self.assertRaises(Rejected):
                restore(gate, scope)
            self.assertEqual(candidates(gate.compiler.workspace, self.clock()), [])

        self.drive(check, **self.options(lambda: (), strict=True, dynamics=True))

    def test_cold_restore_preserves_provenance_and_refuses_scope_or_epoch_change(self):
        bound = None
        old_refs = {}

        async def authorize(j, scope, gate, generation, *, allowed=True):
            segment, resource = scope.coordinate()
            approval = dict(scope.approval(j, generation), allowed=allowed)
            await gate.inbox.receive(Observation(REVIEW_SOURCE, segment, generation, self.clock(),
                canonical(approval), "synthetic", phase="final" if generation == 1 else "edited",
                coverage="covered", threads=(scope.thread,), effects=(resource,)))

        async def intake(j, thread, gate, _provider):
            nonlocal bound
            coordinates = tuple(Channel("main", field, f"main.{field}") for field in sorted(FIELDS))
            bound = ResumeScope(thread, panel.SUBJECT, panel.SCOPE, coordinates)
            fields = {c.field: c for c in coordinates}
            old_refs["biography"] = await self.add(gate, thread, fields["biography"], "Fictional hobby")
            old_refs["expected"] = await self.add(gate, thread, fields["expected"], "Public catalogue",
                                                  until=self.clock() + HOUR)
            await authorize(j, bound, gate, 1)

        async def verify(j, thread, gate, _provider):
            board = gate.compiler.workspace
            with self.assertRaises(Rejected):
                restore(gate, bound)  # The old owner receipt cannot enable a new epoch.
            await authorize(j, bound, gate, 2)
            view = restore(gate, bound)
            self.assertEqual(view.knowledge["main/biography"].ref, old_refs["biography"])
            old = view.knowledge["main/expected"]
            self.assertEqual((old.category, old.ref, old.valid_until),
                             ("historical", old_refs["expected"], self.clock() + HOUR))
            self.assertEqual(candidates(board, self.clock()), [])
            for other in (replace(bound, thread=thread), replace(bound, subject="other"),
                          replace(bound, scope="other"), replace(bound, channels=bound.channels[:-1])):
                with self.assertRaises(Rejected):
                    restore(gate, other)
            await authorize(j, bound, gate, 3, allowed=False)
            with self.assertRaises(Rejected):
                restore(gate, bound)
            await authorize(j, bound, gate, 4)
            t, _ = Threads(j).get(bound.thread)
            Threads(j).transition(bound.thread, t.version, "archived", "End the synthetic identity")
            with self.assertRaises(Rejected):
                restore(gate, bound)

        self.drive(intake, **self.options(lambda: (bound,) if bound else (), strict=True, dynamics=True))
        self.drive(verify, **self.options(lambda: (bound,), strict=True, dynamics=True))

    def test_waiting_revised_resolved_and_reopened_use_the_same_thread_and_sources(self):
        selected = None

        async def cycle(j, thread, gate, _provider):
            nonlocal selected
            fields = {f: Channel("main", f, f"main.{f}") for f in sorted(FIELDS)}
            selected = ResumeScope(thread, panel.SUBJECT, panel.SCOPE, tuple(fields.values()))
            segment, resource = selected.coordinate()

            async def allow(generation):
                await gate.inbox.receive(Observation(REVIEW_SOURCE, segment, generation, self.clock(),
                    canonical(selected.approval(j, generation)), "synthetic",
                    phase="edited" if generation > 1 else "final", coverage="covered",
                    threads=(thread,), effects=(resource,)))

            board = gate.compiler.workspace
            await self.add(gate, thread, fields["biography"], "Follows seasonal releases")
            await self.add(gate, thread, fields["expected"], "Index", until=self.clock() + HOUR)
            await allow(1)
            self.assertEqual(restore(gate, selected).knowledge["main/expected"].category, "historical")
            self.assertEqual(candidates(board, self.clock()), [])
            self.clock.advance(2 * HOUR)
            await allow(2)
            self.assertEqual(candidates(board, self.clock()), [])  # Silence and elapsed time.
            old = await self.add(gate, thread, fields["outcome"], "covered_absent")
            offer, = candidates(board, self.clock())
            self.assertIn(old, offer["refs"])
            self.clock.advance(HOUR // 4)
            again, = candidates(board, self.clock())
            self.assertEqual(offer["id"], again["id"])
            self.assertGreater(offer["score"], again["score"])
            await self.add(gate, thread, fields["phase"], "resolved")
            self.assertEqual(candidates(board, self.clock()), [])
            self.clock.advance(HOUR // 4)
            await self.add(gate, thread, fields["phase"], "reopened")
            self.assertEqual(candidates(board, self.clock()), [])  # Old event predates reopening.
            revised = await self.add(gate, thread, fields["outcome"], "covered_absent")
            restarted, = candidates(board, self.clock())
            self.assertIn(revised, restarted["refs"])
            self.assertNotIn(old, restarted["refs"])
            self.assertNotEqual(offer["id"], restarted["id"])
            self.clock.advance(49 * HOUR)
            await allow(3)
            self.assertEqual(candidates(board, self.clock()), [])

        self.drive(cycle, **self.options(lambda: (selected,) if selected else (), strict=True, dynamics=True))

    def test_pending_change_holds_only_the_matching_topic(self):
        selection = None

        async def check(j, thread, gate, _provider):
            nonlocal selection
            channels = {(topic, f): Channel(topic, f, f"{topic}.{f}") for f in sorted(FIELDS)
                        for topic in ("first", "second")}
            selection = ResumeScope(thread, panel.SUBJECT, panel.SCOPE, tuple(channels.values()))
            for topic in ("first", "second"):
                await self.add(gate, thread, channels[topic, "biography"], "Reads municipal updates")
                await self.add(gate, thread, channels[topic, "expected"], topic, until=self.clock() + HOUR)
            self.clock.advance(2 * HOUR)
            for topic in ("first", "second"):
                await self.add(gate, thread, channels[topic, "outcome"], "covered_absent")
            segment, resource = selection.coordinate()
            await gate.inbox.receive(Observation(REVIEW_SOURCE, segment, 1, self.clock(),
                canonical(selection.approval(j, 1)), "synthetic", coverage="covered",
                threads=(thread,), effects=(resource,)))
            board = gate.compiler.workspace
            self.assertEqual({item["_data"]["goal"] for item in candidates(board, self.clock())},
                             {"first", "second"})
            resources = (stream_fence(channels["first", "phase"].stream),)
            gate.inbox.deps.begin(resources)
            try:
                survivor, = candidates(board, self.clock())
                self.assertEqual(survivor["_data"]["goal"], "second")
            finally:
                gate.inbox.deps.end(resources)

        self.drive(check, **self.options(lambda: (selection,) if selection else (),
                                         strict=True, dynamics=True))

    def test_one_native_slot_reconsiders_the_other_topic_after_completion(self):
        selection = None

        async def check(j, thread, gate, _provider):
            nonlocal selection
            channels = {(topic, f): Channel(topic, f, f"slot.{topic}.{f}") for f in sorted(FIELDS)
                        for topic in ("first", "second")}
            selection = ResumeScope(thread, panel.SUBJECT, panel.SCOPE, tuple(channels.values()))
            for topic in ("first", "second"):
                await self.add(gate, thread, channels[topic, "biography"], "Reads a release index")
                await self.add(gate, thread, channels[topic, "expected"], topic, until=self.clock() + HOUR)
            self.clock.advance(2 * HOUR)
            for topic in ("first", "second"):
                await self.add(gate, thread, channels[topic, "outcome"], "covered_absent")
            await self.add(gate, thread, channels["first", "need"], "First confirmed edition",
                           until=self.clock() + 16 * HOUR)
            self.clock.advance(2 * HOUR)
            segment, resource = selection.coordinate()

            async def allow(generation):
                await gate.inbox.receive(Observation(REVIEW_SOURCE, segment, generation, self.clock(),
                    canonical(selection.approval(j, generation)), "synthetic",
                    phase="edited" if generation > 1 else "final", coverage="covered",
                    threads=(thread,), effects=(resource,)))

            def elected():
                chosen = j.get("cursor", "board", required=True).data["selected"]
                self.assertLessEqual(len(chosen), 1)
                return [j.get("workspace", ident, required=True).data["content"]["data"].get("goal")
                        for ident in chosen]

            await allow(1)
            board = gate.compiler.workspace
            self.assertEqual(len(candidates(board, self.clock())), 2)
            await board.update()
            self.assertEqual(elected(), ["first"])
            await self.add(gate, thread, channels["first", "phase"], "resolved")
            await board.update()
            self.assertNotIn("first", elected())
            self.clock.advance(2 * HOUR)
            await allow(2)
            await board.update()
            self.assertEqual(elected(), ["second"])

        opts = self.options(lambda: (selection,) if selection else (), strict=True, dynamics=True)
        opts["scheduling"] = replace(opts["scheduling"], background=1)
        self.drive(check, **opts)


if __name__ == "__main__":
    unittest.main()
