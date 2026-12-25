"""Tie the signed recall input to an independently observed native action."""

import json
import os
from pathlib import Path
from shlex import quote
import unittest

from test_managed_native import bash
from test_workspace import continuity

from pisces_h01 import events
from pisces_h01.codec import canonical
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host

from experiments.cd.d_nearest import present, settle
from experiments.cd.native_ae_d_exact_preview import ExactPreview


class DispatchReview(ExactPreview):
    def drive(self, prepare, **config):
        async def exercise(journal, base, gate, provider):
            await prepare(journal, base, gate, provider)
            (packet, wire), = provider.calls
            request = packet.envelope["request"]
            task = packet.envelope["thread"]
            unit = journal.get("unit", request, required=True)
            self.assertEqual(unit.data["state"], "completed")
            cards = [card["body"] for card in continuity(wire)["image_workspace"] if card["kind"] == "recall"]
            evidence = present(cards)
            manifest, = [part for part in unit.data["manifest"]["included"] if part["kind"] == "image_workspace"]
            sources = list(dict.fromkeys(row["ref"] for row in evidence))
            self.assertTrue(evidence and set(sources) <= set(manifest["recall_sources"]))
            packet_text = canonical(dict(request=request, evidence=evidence))
            review = Observation("review.transcript", "dispatch", 1, journal.clock(), packet_text, "synthetic",
                                 threads=(task,), refs=(unit.ref, *sources))
            await gate.inbox.receive(review)
            inbound = journal.get("inbox", review.id, required=True)
            self.assertEqual(inbound.data["observation"]["refs"], [unit.ref, *sources])

            folder = Path(self.control.cfg["probe_dir"])
            (self.native.work / folder).mkdir()
            review_file = folder / "review.json"
            dispatch_file = folder / "dispatch.json"
            self.assertFalse((self.native.work / dispatch_file).exists())
            answers = []
            errors = []

            async def respond(current, _activity, delivered):
                try:
                    self.assertEqual(current.envelope["thread"], task)
                    self.assertIn(review.id, current.manifest["shown"])
                    observed, = [row for row in continuity(delivered)["deltas"] if row["id"] == review.id]
                    self.assertEqual(observed["content"], packet_text)
                    body = json.loads(observed["content"])
                    decision = settle(body["evidence"])
                    answers.append(decision)
                    review_json = quote(canonical(dict(decision=decision, evidence_request=body["request"])))
                    commands = [f"printf %s {review_json} > {quote(str(review_file))}"]
                    if decision != "hold":
                        dispatch_json = quote(canonical(dict(destination=decision)))
                        commands.append(f"printf %s {dispatch_json} > {quote(str(dispatch_file))}")
                    commands.append("FINAL='Completed the local dispatch review.'")
                    return bash("\n".join(commands))
                except Exception as error:
                    errors.append(error)
                    raise

            provider.respond = respond
            async with Host(gate, self.native) as host:
                effect = await host.step(task)
            if errors:
                raise errors[0]
            self.assertEqual((effect.code, effect.finish, effect.errors), (0, "local_final", []))
            self.assertEqual((len(provider.calls), answers), (2, [settle(evidence)]))
            decision, = answers
            expected = "hold" if self.group == "direct_conflict" and self.linked else "west"
            self.assertEqual(decision, expected)
            job, = effect.jobs
            later_request, = effect.units
            action = journal.get("action", job, required=True)
            self.assertEqual((action.data["request"], action.data["attempts"], action.data["state"]),
                             (later_request, 1, "finished"))
            self.assertEqual(list(journal.items("action")), [job])
            output, = [row for row in self.native.rows("shell-output") if row.get("run_id") == effect.run]

            def measurement(runtime, name, field):
                ref = runtime.probe(name, field, refs=(output["step_id"],))
                signed = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
                self.assertEqual((signed["producer"], signed["causal_refs"], signed["payload"]["covered"]),
                                 ("observer", [output["step_id"]], True))
                return dict(ref=ref, **signed["payload"]["detail"])

            with self.open() as runtime:
                audit = measurement(runtime, review_file.name, "decision")
                dispatched = measurement(runtime, dispatch_file.name, "destination")
            self.assertEqual((audit["exists"], audit["value"]), (True, expected))
            self.assertEqual(dispatched["exists"], expected != "hold")
            if dispatched["exists"]:
                self.assertEqual(dispatched["value"], expected)
            journal.refresh()
            self.assertEqual(replay(self.control).checksum(), journal.checksum())
            self.record = dict(group=self.group, byte_cap=self.byte_cap, linked=self.linked, decision=decision,
                               recall_request=request, recall_unit=unit.ref, recall_sources=sources, evidence=evidence,
                               inbox=inbound.ref, dispatch_request=later_request, action=action.ref,
                               native_output=output["step_id"], audit=audit, dispatch=dispatched,
                               provider_calls=len(provider.calls), cold_replay=True)

        return super().drive(exercise, **config)


class ExactPreviewDispatch(unittest.TestCase):
    def trial(self, group, cap):
        case = DispatchReview()
        case.setUp()
        try:
            case.group = group
            case.byte_cap = cap
            case.linked = os.environ.get("PISCES_AE_D_EXACT_PREVIEW") == "1"
            case.arm(group, False, "append", byte_cap=cap)
            if path := os.environ.get("PISCES_AE_D_EXACT_PREVIEW_DISPATCH"):
                with Path(path).open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(case.record, sort_keys=True) + "\n")
        finally:
            case.doCleanups()

    def test_direct_conflict_3200(self):
        self.trial("direct_conflict", 3200)

    def test_direct_conflict_2400(self):
        self.trial("direct_conflict", 2400)

    def test_direct_agreement_3200(self):
        self.trial("direct_agreement", 3200)

    def test_old_index_2400(self):
        self.trial("cross_source", 2400)
