"""Check which signed in-flight revisions can invalidate a local dispatch."""

import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
from shlex import quote
import unittest

from test_managed_native import bash
from test_workspace import continuity

from pisces_h01 import events
from pisces_h01.codec import canonical
from pisces_h01.continuity.common_workspace import live as board_live
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.threads import Threads

from experiments.cd.d_nearest import ALIAS, present, settle
from experiments.cd.native_ae_d_exact_preview import ExactPreview


class RevisionFixture(ExactPreview):
    def probe(self, name, refs=()):
        with self.open() as runtime:
            ref = runtime.probe(name, "destination", refs=refs)
            row = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
        self.assertEqual((row["producer"], row["payload"]["covered"]), ("observer", True))
        if refs:
            self.assertEqual(row["causal_refs"], list(refs))
        return dict(ref=ref, parents=row["causal_refs"], **row["payload"]["detail"])

    def action(self, journal, result):
        self.assertEqual((result.code, result.finish, result.errors), (0, "local_final", []))
        job, = result.jobs
        request, = result.units
        action = journal.get("action", job, required=True)
        self.assertEqual((action.data["request"], action.data["attempts"], action.data["state"]),
                         (request, 1, "finished"))
        output, = [row for row in self.native.rows("shell-output") if row.get("run_id") == result.run]
        return dict(ref=action.ref, request=request, output=output["step_id"])

    def drive(self, prepare, **config):
        async def exercise(journal, base, gate, provider):
            await prepare(journal, base, gate, provider)
            (recall, wire), = provider.calls
            task = recall.envelope["thread"]
            recall_unit = journal.get("unit", recall.envelope["request"], required=True)
            cards = [card["body"] for card in continuity(wire)["image_workspace"] if card["kind"] == "recall"]
            evidence = present(cards)
            self.assertEqual(settle(evidence), "west")
            aliases = [row for row in evidence if not row["truncated"] and ALIAS.search(row["excerpt"])]
            alias = aliases[0]
            subject = ALIAS.search(alias["excerpt"])[1]
            sources = tuple(dict.fromkeys(row["ref"] for row in evidence))
            manifest, = [part for part in recall_unit.data["manifest"]["included"] if part["kind"] == "image_workspace"]
            self.assertTrue(set(sources) <= set(manifest["recall_sources"]))
            resource = ("synthetic.review.destination",) if self.condition == "bound_edit" else ()
            initial = Observation("review.transcript", "dispatch", 1, journal.clock(), canonical(evidence),
                                  "synthetic", effects=resource, threads=(task,), refs=(recall_unit.ref, *sources))
            await gate.inbox.receive(initial)
            initial_row = journal.get("inbox", initial.id, required=True)

            folder = Path(self.control.cfg["probe_dir"])
            (self.native.work / folder).mkdir()
            corrected_read = None
            followup = None
            if self.condition == "unrelated_withdrawal":
                other = Threads(journal).open("Unrelated delivery audit")
                source = Observation("review.other", "dispatch", 1, journal.clock(), "Separate delivery record.",
                                     "synthetic", threads=(other,))
                await gate.inbox.receive(source)
                update = replace(source, phase="deleted", coverage="missing", revision=2, content="Record withdrawn.")
            else:
                path = self.native.work / folder / "gauge.json"
                path.write_text(canonical(dict(destination="east")))
                corrected_read = self.probe(path.name)
                corrected = [alias, dict(ref=corrected_read["ref"], kind="observation", status="active",
                                        excerpt=f"Reading {subject} destination {corrected_read['value']}.", truncated=False)]
                followup = replace(initial, phase="edited", revision=2, content=canonical(corrected),
                                   refs=(initial_row.ref, alias["ref"], corrected_read["ref"]))
                if self.condition == "related_withdrawal":
                    update = replace(initial, phase="deleted", coverage="missing", revision=2,
                                     content="Review withdrawn.", refs=(initial_row.ref,))
                    followup = replace(followup, segment="replacement", phase="final", revision=1)
                else:
                    update = followup

            present_old, release_old = asyncio.Event(), asyncio.Event()
            answers = []

            def response(packet, delivered, input_row, filename):
                self.assertIn(input_row.id, packet.manifest["shown"])
                row, = [row for row in continuity(delivered)["deltas"] if row["id"] == input_row.id]
                self.assertEqual(row["content"], input_row.content)
                decision = settle(json.loads(row["content"]))
                answers.append(decision)
                payload = quote(canonical(dict(destination=decision)))
                return bash(f"printf %s {payload} > {quote(str(folder / filename))}\nFINAL='Reviewed this delivery.'")

            async def old_result(packet, _activity, delivered):
                result = response(packet, delivered, initial, "old.json")
                present_old.set()
                await release_old.wait()
                return result

            provider.respond = old_result
            async with Host(gate, self.native) as host:
                pending = asyncio.create_task(host.step(task))
                try:
                    await asyncio.wait_for(present_old.wait(), 18)
                    before, _ = provider.calls[-1]
                    if self.condition == "unrelated_withdrawal":
                        self.assertNotIn(source.id, before.manifest["shown"])
                    resource_bound = bool(set(before.envelope["readset"]) & {"synthetic.review.destination"})
                    self.assertEqual(resource_bound, bool(resource))
                    self.assertTrue(gate.valid(before.envelope, allow_pending=True))
                    board_part, = [part for part in before.manifest["included"]
                                   if part["kind"] == "image_workspace" and "common_board" in part]
                    board = gate.compiler.workspace
                    self.assertTrue(board_live(board, before.envelope, board_part))
                    async with gate.inbox.lock:
                        receiving = asyncio.create_task(gate.inbox.receive(update))
                        await asyncio.sleep(0)
                        queued_valid = gate.valid(before.envelope, allow_pending=True)
                    await receiving
                    committed_valid = gate.valid(before.envelope, allow_pending=True)
                    versions_valid = gate.inbox.deps.valid(before.envelope["readset"])
                    board_valid = board_live(board, before.envelope, board_part)
                finally:
                    release_old.set()
                old = await pending
                authorized = self.condition == "unrelated_withdrawal"
                queued_expected = self.condition in ("unbound_edit", "unrelated_withdrawal")
                self.assertEqual((queued_valid, committed_valid), (queued_expected, authorized))
                self.assertEqual((versions_valid, board_valid), (queued_expected, authorized))
                update_row = journal.get("inbox", update.id, required=True)
                old_request, = old.units
                old_action = None
                if authorized:
                    old_action = self.action(journal, old)
                    old_parents = (old_action["output"],)
                else:
                    self.assertEqual((old.finish, old.jobs), ("stale", []))
                    old_parents = (old.run,)
                old_read = self.probe("old.json", old_parents)
                self.assertEqual(old_read["exists"], authorized)
                self.assertEqual(old_read.get("value"), "west" if authorized else None)

                new_action = new_read = None
                if followup:
                    if followup is not update:
                        await gate.inbox.receive(followup)

                    async def new_result(packet, _activity, delivered):
                        self.assertNotIn(initial.id, packet.manifest["shown"])
                        return response(packet, delivered, followup, "current.json")

                    provider.respond = new_result
                    new_action = self.action(journal, await host.step(task))
                    new_read = self.probe("current.json", (new_action["output"],))
                    self.assertEqual((new_read["exists"], new_read.get("value")), (True, "east"))

            self.assertEqual(answers, ["west", "east"] if followup else ["west"])
            self.assertEqual(len(journal.items("action")), int(authorized) + int(bool(followup)))
            self.assertEqual(len(provider.calls), 3 if followup else 2)
            journal.refresh()
            self.assertEqual(replay(self.control).checksum(), journal.checksum())
            self.evidence = dict(condition=self.condition, resource_bound=resource_bound, review=initial_row.ref,
                                 first_recall=recall_unit.ref, update=update_row.ref, old_request=old_request,
                                 old_state=old.finish, old_run=old.run, valid_while_queued=queued_valid,
                                 valid_after_commit=committed_valid, resource_versions_valid=versions_valid,
                                 common_board_valid=board_valid,
                                 answers=answers, old_action=old_action, old_read=old_read, new_action=new_action,
                                 new_read=new_read, corrected_read=corrected_read, provider_calls=len(provider.calls),
                                 cold_replay=True)

        return super().drive(exercise, **config)


class DispatchRevision(unittest.TestCase):
    def exercise(self, condition):
        case = RevisionFixture()
        case.setUp()
        try:
            case.condition = condition
            case.arm("direct_agreement", False, "append", byte_cap=3200)
            if output := os.environ.get("PISCES_AE_D_DISPATCH_REVISION"):
                with Path(output).open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(case.evidence, sort_keys=True) + "\n")
        finally:
            case.doCleanups()

    def test_related_withdrawal(self):
        self.exercise("related_withdrawal")

    def test_bound_edit(self):
        self.exercise("bound_edit")

    def test_unbound_edit(self):
        self.exercise("unbound_edit")

    def test_unrelated_withdrawal(self):
        self.exercise("unrelated_withdrawal")
