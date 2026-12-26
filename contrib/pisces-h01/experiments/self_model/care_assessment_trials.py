"""Exercise locally generated B9 sources, separate from the original archive."""
from dataclasses import replace
import json
import os
from pathlib import Path

from continuity_fixture import AsyncCase, invoke
from experiments.care_loop.native_projection import TypedSample, encode_sample
from experiments.care_loop.test_native_workspace_path import NativeWorkspaceBoundary
from pisces_h01.codec import canonical, hashed
from pisces_h01.continuity.care_candidate import (
    CareReview, KIND, REVIEW_SOURCE, SOURCE, authority_coordinate, candidates,
)
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.threads import Threads
from test_workspace import continuity


class Assessment(AsyncCase):
    settings = {"identity_scope": "informed_test"}

    def test_signed_internal_assessment_has_no_effect_approval(self):
        definition = json.loads(Path(__file__).with_name("paired_care_intake.json").read_text())
        reviews = []
        opts = NativeWorkspaceBoundary.opts(self)
        opts["options"].update(care_reviews=lambda: tuple(reviews), care_review_epoch=True)

        async def run(j, thread, gate, provider):
            subject, scope = "Weather station", "local-projection"
            opportunity = "Assess whether the two readings warrant another observation."
            observations, refs, digests = [], [], []
            for i, text in enumerate(definition["b9"]["fixtures"]):
                body = encode_sample(TypedSample(subject, scope, f"reading-{i}", text))
                obs = Observation(SOURCE, f"assessment.{i}", 1, self.clock(), body, "synthetic",
                                  threads=(thread,), coverage="covered")
                await gate.inbox.receive(obs)
                observations.append(obs)
                refs.append(j.get("inbox", obs.id, required=True).ref)
                digests.append(hashed(body))
            self.assertIsNone(Threads(j).get(thread)[0].data["goal"])
            base = CareReview(thread, subject, scope, None, tuple(refs), tuple(digests),
                              1.0, self.clock() + 100000)
            proposed = replace(base, opportunity=opportunity)
            board = gate.compiler.workspace
            segment, resource = authority_coordinate(thread, subject, scope, None, opportunity=opportunity)

            async def sign(revision, *, allow=True, purpose="assessment_only"):
                content = canonical(dict(schema="pisces.care.synthetic-opportunity-review/1",
                                         grant=j.grant, epoch=j.epoch, thread=thread, subject=subject,
                                         scope=scope, opportunity=opportunity, purpose=purpose, allowed=allow,
                                         generation=revision, evidence_digest=hashed(
                                             [refs, digests, proposed.priority, proposed.expires_at])))
                obs = Observation(REVIEW_SOURCE, segment, revision, self.clock(), content, "synthetic",
                                  phase="final" if revision == 1 else "edited", coverage="covered",
                                  threads=(thread,), effects=(resource,))
                await gate.inbox.receive(obs)
                return replace(proposed, authority_ref=j.get("inbox", obs.id, required=True).ref)

            for review in (base, proposed, await sign(1, purpose="execute")):
                reviews[:] = [review]
                self.assertEqual(candidates(board, self.clock()), [])

            approved = await sign(2)
            for altered in (replace(approved, expires_at=approved.expires_at + 1),
                            replace(approved, refs=approved.refs[:1], content_hashes=approved.content_hashes[:1])):
                reviews[:] = [altered]
                self.assertEqual(candidates(board, self.clock()), [])
            reviews[:] = [approved]
            self.assertEqual(len(candidates(board, self.clock())), 1)
            await board.update(reader=thread)
            await board.drain()

            async def respond(packet, _activity, wire):
                frame = continuity(wire)
                card, = [item for item in frame["image_workspace"] if item["kind"] == KIND]
                self.assertEqual(card["body"], dict(opportunity=opportunity, source_refs=refs,
                                                    state="internal_assessment_only"))
                self.assertNotIn("communication", frame)
                self.assertNotIn(approved.authority_ref, canonical(frame))
                self.assertTrue(gate.valid(packet.envelope, allow_pending=True))
                await sign(3, allow=False)
                self.assertFalse(gate.valid(packet.envelope, allow_pending=True))
                return "Offline assessment only."

            provider.respond = respond
            result = await gate.submit(invoke(thread, preferred_backend="codex"))
            self.assertFalse(result.usable)
            self.assertEqual(len(provider.calls), 1)
            self.assertEqual(candidates(board, self.clock()), [])
            reviews[:] = [await sign(4)]
            self.assertEqual(len(candidates(board, self.clock())), 1)
            deletion = replace(observations[0], revision=2, phase="deleted", coverage="missing")
            await gate.inbox.receive(deletion)
            self.assertEqual(candidates(board, self.clock()), [])
            self.assertFalse(j.items("action"))
            self.assertFalse(j.items("reply"))
            self.assertFalse(gate.ledger.pending())
            self.assertEqual(replay(self.control).checksum(), j.checksum())
            output = Path(os.environ["PISCES_LOCAL_CARE_RESULT"])
            output.write_text(canonical(dict(original_b9="NOT_RUN", formal_b="NOT_RUN", sources=refs,
                                               offline_calls=1, external_calls=0, actions=0, replies=0,
                                               refusal_invalidated=True, withdrawn_source_blocked=True)) + "\n")

        self.drive(run, **opts)
