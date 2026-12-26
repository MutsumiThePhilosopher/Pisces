"""Check safety at the inherited Care admission boundary."""
from dataclasses import replace

from experiments.care_loop.native_projection import TypedSample, encode_sample
from experiments.personal_state import replay as panel
from pisces_h01.codec import canonical
from pisces_h01.continuity import care_candidate as care
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.personal_state import Channel, PersonalState

from .run import HOUR


class HistoryReview(panel.AsyncCase):
    settings = panel.NativeCareAndThought.settings
    options = panel.NativePanels.options
    add = panel.NativePanels.add

    def test_current_review_expiry_and_low_confidence(self):
        source = None

        async def exercise(j, thread, gate, provider):
            nonlocal source
            purpose = Channel("desk", "goal", "history.review.goal")
            need = Channel("desk", "need", "history.review.need")
            source = PersonalState(gate, thread, panel.SUBJECT, panel.SCOPE, (purpose, need),
                                   carry_history=True)
            goal = "Prepare the open reading list"
            await self.add(gate, thread, purpose, goal)
            weak = Observation(care.SOURCE, need.segment, 1, self.clock(),
                               encode_sample(TypedSample(panel.SUBJECT, panel.SCOPE, need.label,
                                                         "Possible handout title", confidence=.2)),
                               "synthetic", coverage="covered", threads=(thread,))
            await gate.inbox.receive(weak)
            self.clock.advance(48*HOUR)
            board = gate.compiler.workspace
            self.assertFalse(care.candidates(board, self.clock()))
            segment, effect = care.authority_coordinate(thread, panel.SUBJECT, panel.SCOPE, goal)
            value = dict(schema="pisces.care.synthetic-review/1", grant=j.grant, epoch=j.epoch,
                         thread=thread, subject=panel.SUBJECT, scope=panel.SCOPE, goal=goal,
                         allowed=True, generation=1)
            first = Observation(care.REVIEW_SOURCE, segment, 1, self.clock(), canonical(value),
                                "synthetic", coverage="covered", threads=(thread,), effects=(effect,))
            await gate.inbox.receive(first)
            self.assertFalse(care.candidates(board, self.clock()))

            value.update(history=True, generation=2)
            second = replace(first, revision=2, phase="edited", content=canonical(value))
            await gate.inbox.receive(second)
            card, = care.candidates(board, self.clock())
            self.assertEqual(card["_data"]["carried"], {"need_state":"unknown"})
            self.clock.advance(HOUR)
            self.assertFalse(care.candidates(board, self.clock()))
            self.assertEqual(source.read().concerns["desk"].state, "active")
            self.assertFalse(provider.calls)
            self.assertFalse(j.items("action"))
            self.assertEqual(replay(self.control).checksum(), j.checksum())

        self.drive(exercise, **self.options(lambda: source.reviews() if source else (), strict=True))

    def test_signed_resolution_blocks_reissued_review(self):
        source = None

        async def exercise(j, thread, gate, _provider):
            nonlocal source
            purpose = Channel("desk", "goal", "history.resolve.goal")
            phase = Channel("desk", "phase", "history.resolve.phase")
            source = PersonalState(gate, thread, panel.SUBJECT, panel.SCOPE, (purpose, phase),
                                   carry_history=True)
            goal = "Prepare the supplied reading list"
            await self.add(gate, thread, purpose, goal)
            await self.add(gate, thread, phase, "reopened")
            self.clock.advance(48*HOUR)
            segment, effect = care.authority_coordinate(thread, panel.SUBJECT, panel.SCOPE, goal)
            value = dict(schema="pisces.care.synthetic-review/1", grant=j.grant, epoch=j.epoch,
                         thread=thread, subject=panel.SUBJECT, scope=panel.SCOPE, goal=goal,
                         allowed=True, generation=1, history=True)
            obs = Observation(care.REVIEW_SOURCE, segment, 1, self.clock(), canonical(value),
                              "synthetic", coverage="covered", threads=(thread,), effects=(effect,))
            await gate.inbox.receive(obs)
            board = gate.compiler.workspace
            first, = care.candidates(board, self.clock())
            self.assertTrue(care.current(board, {"kind": first["kind"], "refs": first["refs"],
                            "target": first["target"], "changed": first["changed"], "data": first["_data"]}))
            # Terminal evidence enters through the existing fixture report,
            # as after a trusted observer verifies the intended artifact.
            self.clock.advance(1)
            await self.add(gate, thread, phase, "resolved")
            self.assertEqual(source.read().concerns["desk"].state, "resolved")
            self.assertFalse(care.candidates(board, self.clock()))
            value["generation"] = 2
            await gate.inbox.receive(replace(obs, revision=2, occurred=self.clock(), phase="edited",
                                            content=canonical(value)))
            self.assertFalse(care.candidates(board, self.clock()))
            self.assertEqual(replay(self.control).checksum(), j.checksum())

        self.drive(exercise, **self.options(lambda: source.reviews() if source else (), strict=True))
