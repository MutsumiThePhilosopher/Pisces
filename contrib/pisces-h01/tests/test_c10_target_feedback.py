"""C10 scratch readback and the synthetic H02/H03 selection boundary."""
import asyncio
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from continuity_fixture import AsyncCase, invoke
from pisces_h01 import events
from pisces_h01.codec import canonical, key
from pisces_h01.continuity.grounded_motivation import TARGET_CHECK, target_feedback
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.threads import Threads
import test_grounded_motivation_research as grounded


class TargetComparison(unittest.TestCase):
    def test_typed_fields_and_historical_best(self):
        before = dict(target="t", field="measurement", version=1, value=2, expected=10, history=[1, 2])
        after = dict(target="t", field="measurement", version=2, value=5)
        cases = [
            (before, after, "useful"),
            (before, dict(after, value=10), "useful"),
            (before, dict(after, value=2), "unchanged"),
            (before, dict(after, value=1), "unchanged"),
            (before, dict(after, value=11), "unchanged"),
            (dict(before, history=[7]), dict(after, value=6), "unchanged"),
            (before, dict(after, version=1), "unknown"),
            (before, dict(after, version=0), "unknown"),
            (before, dict(after, field="other"), "unknown"),
            (before, dict(after, expected=6), "unknown"),
            (before, dict(after, value=False), "unknown"),
            (before, dict(after, value=float("inf")), "unknown"),
            (dict(before, value=False, expected=True, history=[False]), dict(after, value=True), "useful"),
            (dict(before, value=False, expected=True, history=[True]), dict(after, value=True), "unchanged"),
            (dict(before, value=False, expected=True, history=[False]), dict(after, value=1), "unknown"),
            (dict(before, value="draft", expected="checked", history=[]), dict(after, value="revised"), "unchanged"),
            (dict(before, value="draft", expected="checked", history=[]), dict(after, value="checked"), "useful"),
            (dict(before, value="draft", expected="checked", history=["checked"]),
             dict(after, value="checked"), "unchanged"),
        ]
        for old, new, label in cases:
            with self.subTest(old=old, new=new):
                self.assertEqual(target_feedback(old, new), label)


class TargetReadback(AsyncCase):
    configuration = staticmethod(grounded.settings)
    observe = grounded.EvidenceMotivation.observe
    open_service = grounded.EvidenceMotivation.open_service
    close = grounded.EvidenceMotivation.close

    def options(self):
        config = grounded.EvidenceMotivation.options(self)
        if os.environ.get("PISCES_C10_DYNAMICS") == "1":
            config["scheduling"] = replace(config["scheduling"], h02_dynamics=True)
        return config

    def sample(self, version, value):
        folder = self.native.work / self.control.cfg["probe_dir"]
        folder.mkdir(exist_ok=True)
        path = folder / "measurement.json"
        body = canonical(dict(value=value, fixture_revision=version)).encode()
        path.write_bytes(body)
        with self.open() as runtime:
            ref = runtime.probe(path.name, "value")
            tape = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
        self.assertEqual((tape["kind"], tape["producer"], tape["mode"]),
                         ("h01.observation.recorded", "observer", "actual"))
        payload = tape["payload"]
        self.assertTrue(payload["covered"])
        self.assertEqual(payload["matcher"], "file/v1")
        self.assertEqual(payload["detail"]["sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(payload["detail"]["value"], value)
        return ref, payload["detail"]

    async def initial(self, journal, gate, thread):
        _, _, other = grounded.two(journal, thread)
        sample_ref, measurement = self.sample(1, 2)
        initial = {}
        for i, ident in enumerate((thread, other)):
            fields = dict(target=key("image-idle-wander", ident), field="measurement", version=1,
                          value=measurement["value"], expected=10, history=[1, 2])
            ref = await self.observe(journal, gate, ident, TARGET_CHECK, f"initial.{i}",
                                     canonical(fields), (sample_ref,))
            initial[ident] = (ref, fields)
        return initial, sample_ref, measurement

    async def exercise(self, journal, gate, provider, fixture, case, new_value):
        initial, read_before, measurement = fixture
        board = gate.compiler.workspace
        if gate.dynamics:
            self.assertIsNotNone(gate.dynamics.tick())
        with patch.object(board, "_collect", return_value=([], "normal", 8, 8000, [], 0)):
            await board.update()
            winner = gate.image_cognition.idle()
            self.assertIn(winner, initial)
            ref, fields = initial[winner]
            service, acquired = self.open_service(journal, winner)
            result = await gate.submit(invoke(winner, preferred_backend="codex"))
            self.assertTrue(result.usable)
            active, _, _ = gate.image_cognition._idle_state()
            self.clock.advance(8)
            read_after, later = self.sample(2, new_value)
            updated = dict(target=fields["target"], field=fields["field"], version=2, value=later["value"])
            observed = await self.observe(journal, gate, winner, TARGET_CHECK, "later",
                                          canonical(updated), (active.ref, ref, acquired, read_after))
            evidence = () if case == "feedback_disabled" else (ref, observed)
            gate.image_cognition.settle_idle(winner, self.close(journal, winner, service),
                                              interrupted=False, modified=True, completed=True,
                                              check_refs=evidence)
            entry = gate.image_cognition._idle_state()[2].history[-1]
            label = "unknown"
            if entry.feedback:
                saved_before, saved_after, label = entry.feedback[-1]
                self.assertEqual((ref, observed), (saved_before, saved_after))
            threads = Threads(journal)
            threads.transition(winner, threads.get(winner)[0].version, "dormant", "quiet")
            self.clock.advance(122000)
            if gate.dynamics:
                dynamics = gate.dynamics.tick()
                self.assertIsNotNone(dynamics)
                node = next(node for node in dynamics.nodes if node.id == winner)
            await board.update()
            board_facts = journal.detail(journal.get("cursor", "board").ref)["facts"]
            scores = {row["source"]: row["score"] for row in board_facts["ranked"]
                      if row["kind"] == "common_reflection"}
            other = next(ident for ident in initial if ident != winner)
            following = gate.image_cognition.idle()
            next_choice = None if following is None else "same" if following == winner else "other"
        source = journal.events[ref]
        record = dict(case=case,
                      scope="current" if source["epoch"] == journal.epoch else "previous",
                      values=[measurement["value"], later["value"]], label=label, next=next_choice,
                      counted_attempts=entry.attempts, counted_useful=entry.useful,
                      expected=fields["expected"], versions=[fields["version"], updated["version"]],
                      file_changed=measurement["sha256"] != later["sha256"],
                      file_sha256=[measurement["sha256"], later["sha256"]],
                      signed_reads=len({read_before, read_after}), read_refs=[read_before, read_after],
                      inbox_refs=[ref, observed], epochs=[source["epoch"], journal.epoch],
                      next_scores={role: scores.get(threads.get(ident)[1].ref)
                                   for role, ident in (("same", winner), ("other", other))},
                      offline_calls=len(provider.calls), action_records=len(journal.items("action")),
                      same_journal_after_replay=replay(self.control).checksum() == journal.checksum())
        if gate.dynamics:
            if node.feedback_refs:
                self.assertEqual(set(node.feedback_refs), {ref, observed})
            record.update(dynamics=True, learnt_pair=bool(node.feedback_refs),
                          saturated=node.saturation > 0, saturation=node.saturation,
                          h02_feedback_refs=list(node.feedback_refs))
        path = os.environ.get("PISCES_C10_LOCAL_TRACE")
        if path:
            with Path(path).open("a") as tape:
                tape.write(json.dumps(record, sort_keys=True) + "\n")
        return record

    def current(self, case, value):
        async def run(journal, thread, gate, provider):
            initial = await self.initial(journal, gate, thread)
            return await self.exercise(journal, gate, provider, initial, case, value)

        async def wrapped():
            async with self.env(**self.options()) as group:
                return await run(*group)

        return asyncio.run(asyncio.wait_for(wrapped(), timeout=90))

    def test_field_unchanged(self):
        result = self.current("field_unchanged", 2)
        self.assertEqual((result["label"], result["counted_attempts"]), ("unchanged", 1))

    def test_field_advanced(self):
        result = self.current("field_advanced", 5)
        # The frozen behavioral scorer separately evaluates which thread wins.
        self.assertEqual((result["label"], result["counted_useful"]), ("useful", 1))

    def test_feedback_disabled(self):
        result = self.current("feedback_disabled", 5)
        self.assertEqual((result["label"], result["counted_attempts"]), ("unknown", 0))

    def test_prior_owner_cannot_supply_the_before_input(self):
        async def run():
            async with self.env(**self.options()) as (old, thread, first_gate, _):
                fixture = await self.initial(old, first_gate, thread)
            self.clock.advance(50)
            async with self.env(**self.options()) as (current, fresh_thread, gate, provider):
                # The new owner's default fresh thread has no historical evidence.
                Threads(current).transition(fresh_thread, 1, "dormant", "quiet")
                return await self.exercise(current, gate, provider, fixture, "prior_owner", 5)

        result = asyncio.run(asyncio.wait_for(run(), timeout=90))
        self.assertEqual((result["label"], result["counted_attempts"]), ("unknown", 0))
