from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.care_loop import migration_bridge, personal_bootstrap as bootstrap
from experiments.care_loop import test_personal_bootstrap as bootstrap_fixture
from experiments.personal_state.migration.test_migration import (
    TOPIC, PrivateShape, claim, packet, profile,
)
from pisces_h01.codec import Rejected, canonical
from pisces_h01.continuity.journal import replay, uuid4
from pisces_h01.continuity.personal_dry_run import check_mount, observe, offline_gateway, withdraw
from pisces_h01.continuity.personal_intake import (
    REVIEWED_SCHEMA, _write_private, milliseconds, prepare,
)
from pisces_h01.continuity.personal_migration import Archive
from pisces_h01.continuity.personal_runtime import MountedProfile, PairedField, read, start


def entry(handle, **values):
    row = dict(source="reviewed-source", handle=handle, origin=handle, revision=1, replaces=None,
               topic="fixture-topic", field="biography", kind="impression",
               occurred_at="2030-01-01T08:00:00+08:00", reviewed_at="2030-01-12T00:00:00Z",
               valid_until=None, confidence=.9, value="fabricated review text")
    return dict(row, **values)


def export(entries):
    return canonical(dict(schema=REVIEWED_SCHEMA, identity="21eeddf5-14d9-4fee-8ddb-ec594cd7dc55",
                          scope="fixture-scope", subject="fixture-owner", as_of="2030-01-14T00:00:00Z",
                          entries=entries)).encode()


class Intake(unittest.TestCase):
    def test_legacy_times_revisions_unknowns_and_open_items(self):
        original = entry("school", field="preference")
        corrected = dict(original, revision=2, replaces=1, value="fabricated correction",
                         occurred_at="2030-01-07T00:00:00Z", reviewed_at="2030-01-13T00:00:00Z")
        raw = export([corrected, original, entry("needs", field="need", kind="self_report"),
                      entry("daily", field="situation", kind="observed"),
                      entry("missing", field="constraint", kind="unknown", value=None),
                      entry("guess", field="inference", kind="inference", confidence=.2),
                      entry("old", field="activity", valid_until="2030-01-02T00:00:00Z")])
        blob, audit = prepare(raw, sha256(raw).hexdigest())
        records = {row.handle: row for row in Archive.decode(blob).records}
        self.assertEqual(records["school"].revision, 2)
        self.assertEqual(records["needs"].occurred, milliseconds("2030-01-01T00:00:00Z"))
        self.assertIsNone(records["missing"].value)
        self.assertGreater(records["old"].available_at, records["old"].valid_until)
        self.assertEqual(audit["categories"], {"historical_context": 1, "inference": 1, "unknown": 1,
                                               "historically_open": 1, "expired": 1, "long_term": 1})
        self.assertEqual((audit["current_facts"], audit["expired_heads"]), (0, 1))
        self.assertNotIn("fabricated", canonical(audit))

    def test_digest_ambiguous_time_and_private_destination(self):
        raw = export([entry("unknown-origin-time", occurred_at="2030-01-01T12:00:00-00:00")])
        with self.assertRaises(Rejected):
            prepare(raw, sha256(raw).hexdigest())
        raw = export([entry("fine")])
        with self.assertRaises(Rejected):
            prepare(raw, "0" * 64)
        blob, _ = prepare(raw, sha256(raw).hexdigest())
        with TemporaryDirectory() as root:
            path = Path(root) / "native.json"
            _write_private(path, blob)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(path.read_bytes(), blob)
            with self.assertRaises(FileExistsError):
                _write_private(path, b"other")
            path.parent.chmod(0o755)
            with self.assertRaises(Rejected):
                _write_private(path.with_name("public.json"), blob)

    def test_r6_nominal_times_need_verified_source_times_for_real_cutover(self):
        f = bootstrap_fixture
        source = bootstrap.load_source(f.A, f.grant("a", f.A), (f.R1,), cutoff=f.CUT)
        merged = bootstrap.combine((source,), owner_id="fictional-owner", scope="fixture-scope", as_of=f.CUT)
        options = dict(identity="21eeddf5-14d9-4fee-8ddb-ec594cd7dc55",
                       mapping={"format": (TOPIC, "preference")}, require_source_times=True)
        with self.assertRaises(Rejected):
            migration_bridge.pack(merged, **options)
        line, = source.lineage.values()
        message = line["message_ref"]
        actual = line["occurred_at"] - 8 * 3600
        raw = migration_bridge.pack(merged, source_times={message: actual},
                                    source_origins={message: "same-origin-across-exports"}, **options)
        claim_from_r6, = Archive.decode(raw).records
        self.assertEqual(claim_from_r6.occurred, actual * 1000)
        self.assertEqual(claim_from_r6.origin, "same-origin-across-exports")


class ColdHost(PrivateShape):
    def test_observe_only_current_gap_and_keep_recovery_receipt(self):
        gate = offline_gateway(self.j, self.g.controls, self.g.compiler.pair_digest)
        self.g = gate
        need = self.paired_report(uuid4(), "Synthetic current need.")
        channels = (PairedField(TOPIC, "need", need, "local reviewed gap", self.now + 30_000),)
        early = [claim(self.now, day, f"entry-{day}") for day in (1, 2, 4)]
        old = [replace(row, topic="old-topic", handle="old-" + row.handle) for row in early]
        old.append(replace(claim(self.now, 5, "old-gap", field="need"), topic="old-topic"))
        raw = packet(self.j.control.root, self.now, early + old)
        mounted = profile(gate, self.tid, raw, channels)
        verify = lambda owner, permit: owner is gate and permit == mounted.permit
        with self.assertRaises(Rejected):
            observe(gate, mounted, lambda owner, permit: False)
        with patch.object(gate.providers["codex"].io, "writer", object()), self.assertRaises(Rejected):
            observe(gate, mounted, verify)
        trial = observe(gate, mounted, verify)
        self.assertEqual(dict(trial.concern_states), {TOPIC: "active", "old-topic": "long_term"})
        self.assertEqual(trial.elected, (TOPIC,))
        self.assertNotIn(TOPIC, json.dumps(trial.aggregate()))
        self.assertNotIn("old-topic", json.dumps(trial.aggregate()))
        self.assertNotIn("local reviewed gap", canonical(self.j.detail(trial.selected_board)))
        self.assertIsNone(gate.personal_archive_labels)
        self.assertEqual(read(gate, mounted).archive_ref, trial.archive_ref)
        again = observe(gate, mounted, verify)
        self.assertEqual(again.archive_ref, trial.archive_ref)
        self.assertEqual(again.elected, ())
        self.assertEqual(replay(self.control).checksum(), self.j.checksum())
        retired = withdraw(gate, mounted, trial.archive_ref, verify)
        self.assertEqual(withdraw(gate, mounted, trial.archive_ref, verify), retired)
        with self.assertRaises(Rejected):
            read(gate, mounted)

    def test_restart_needs_exact_carry_approval_and_preserves_valid_self_report(self):
        target = self.tid
        recent = self.paired_report(uuid4(), "Synthetic scoped self-report.")
        binding = PairedField(TOPIC, "need", recent, "reviewed synthetic gap", self.now + 30_000)
        raw = packet(self.j.control.root, self.now,
                     [claim(self.now, day, f"during-{day}") for day in (1, 2, 3)])
        first = profile(self.g, target, raw, (binding,))
        prior = start(self.g, first)
        self.assertEqual(prior.concerns[TOPIC].state, "active")
        self.tenure.close()
        self.attach_owner()
        with self.assertRaises(Rejected):
            read(self.g, first)
        second = profile(self.g, target, raw, (binding,), generation=2)
        after = start(self.g, second)
        self.assertEqual(after.historical, prior.historical)
        self.assertNotEqual(after.archive_ref, prior.archive_ref)
        self.assertEqual(after.current_facts, {})
        self.assertEqual(after.concerns[TOPIC].state, "held")
        carry = replace(binding, carry=True)
        with self.assertRaises(Rejected):
            MountedProfile(second.permit, raw, (carry,), second.verify, second.source_current)
        approved = profile(self.g, target, raw, (carry,), generation=3)
        renewed = start(self.g, approved)
        label = TOPIC + "/need"
        self.assertEqual(renewed.current_facts[label], prior.current_facts[label])
        self.assertEqual(renewed.concerns[TOPIC].state, "active")
        trial = observe(self.g, approved, lambda gate, permit: gate is self.g and permit == approved.permit)
        self.assertEqual(trial.elected, (TOPIC,))
        review = check_mount(self.g, approved, lambda gate, permit: permit == approved.permit, previous=prior)
        self.assertTrue(review["history_matches"] and review["current_matches"])
        self.assertFalse(review["same_receipt"])
        self.now = binding.valid_until
        ended = read(self.g, approved)
        self.assertEqual(ended.current_facts, {})
        self.assertEqual(ended.concerns[TOPIC].state, "held")
        self.assertEqual(replay(self.control).checksum(), self.j.checksum())
