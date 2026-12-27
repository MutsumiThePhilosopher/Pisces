"""Migration and temporal regressions with entirely fabricated source records."""
from dataclasses import asdict, replace
import json
import unittest

from continuity_fixture import invoke
from test_workspace import continuity
import test_cwm_owner

from experiments.care_loop import migration_bridge
from experiments.care_loop import personal_bootstrap as bootstrap
from experiments.care_loop import test_personal_bootstrap as bootstrap_fixture
from experiments.personal_state import replay as panel
from pisces_h01.codec import Rejected, canonical
from pisces_h01.continuity import cwm_scope
from pisces_h01.continuity.care_candidate import KIND, candidates
from pisces_h01.continuity.cwm_observer_producer import SourceMapping
from pisces_h01.continuity.communication import CONVERSATION
from pisces_h01.continuity.inbox import PairedEvent
from pisces_h01.continuity.journal import replay, uuid4
from pisces_h01.continuity.longitudinal_care import derive
from pisces_h01.continuity.personal_migration import (
    Archive, HistoricalClaim, Permit, SCHEMA, apply, retire,
)
from pisces_h01.continuity.personal_runtime import (
    ApprovedLabels, CwmField, MountedProfile, PairedField, binding_digest,
    read, source_version, start,
)
from pisces_h01.continuity.personal_state import DAY, Channel, Knowledge

TOPIC = "harbor"
ARCHIVE_MARKER = "archival fixture marker with no provider permission"


def claim(now, days, handle, *, origin=None, field="biography", kind="self_report", value=ARCHIVE_MARKER):
    return HistoricalClaim("fixture-catalogue", handle, origin or handle, 1, None,
                           TOPIC, field, kind, now - days * DAY, now, None, 1., value)


def packet(identity, now, records, *, subject=panel.SUBJECT, scope=panel.SCOPE):
    return canonical(dict(schema=SCHEMA, identity=identity, subject=subject, scope=scope,
                         as_of=now, records=[asdict(row) for row in records])).encode()


def profile(gate, thread, raw, channels=(), generation=1, *, consent="fixture-consent", verifier=None,
            source_head=None):
    archive = Archive.decode(raw)
    j = gate.j
    permit = Permit(consent, archive.identity, archive.subject, archive.scope, thread,
                    j._domain, j.grant, j.epoch, generation, j.clock() + 150 * DAY,
                    archive.fingerprint, binding_digest(channels))
    heads = {(r.source, r.handle): source_version(r) for r in archive.records}
    return MountedProfile(permit, raw, channels, verifier or (lambda scope: scope == permit),
                          source_head or (lambda v: heads.get((v.source, v.handle)) == v))


class PacketTests(unittest.TestCase):
    def test_bridge_preserves_source_time_and_revision(self):
        f = bootstrap_fixture
        a = bootstrap.load_source(f.A, f.grant("a", f.A), (f.R1,), cutoff=f.CUT)
        # A later review of yesterday's evidence must preserve the time of the evidence.
        edit = replace(f.R2, reviewed_at="2030-01-03T14:00:00Z")
        b = bootstrap.load_source(f.B, f.grant("b", f.B), (edit,), cutoff=f.CUT)
        merged = bootstrap.combine((a, b), owner_id="fictional-owner", scope="fixture-scope", as_of=f.CUT)
        raw = migration_bridge.pack(merged, identity="21eeddf5-14d9-4fee-8ddb-ec594cd7dc55",
                                    mapping={"format": (TOPIC, "preference")})
        leaf, = Archive.decode(raw).records
        self.assertEqual((leaf.value, leaf.revision, leaf.replaces), ("historical beta", 2, 1))
        self.assertEqual(leaf.occurred, bootstrap.utc("2030-01-02T01:00:00Z") * 1000)
        self.assertEqual(leaf.available_at, bootstrap.utc(edit.reviewed_at) * 1000)
        self.assertNotIn(b"synthetic view", raw)

    def test_bad_time_duplicate_keys_and_resurrection_are_rejected(self):
        identity = "21eeddf5-14d9-4fee-8ddb-ec594cd7dc55"
        now = 1000 * DAY
        old = claim(now, 1, "card")
        with self.assertRaises(Rejected):
            Archive.decode(packet(identity, now, [replace(old, available_at=now + 1)]))
        with self.assertRaises(Rejected):
            Archive.decode(packet(identity, now, [old, replace(old, value="altered current revision")]))
        withdrawn = replace(old, revision=2, replaces=1, kind="withdrawn", value=None, confidence=0.)
        with self.assertRaises(Rejected):
            Archive.decode(packet(identity, now, [old, withdrawn, replace(old, revision=3, replaces=2)]))
        bad = packet(identity, now, [old]).replace(b'"scope":', b'"scope":"duplicate","scope":')
        with self.assertRaises(Rejected):
            Archive.decode(bad)

    def test_independent_formation_decay_and_silence(self):
        now = 1000 * DAY
        first, other = claim(now, 25, "first"), claim(now, 5, "other")
        duplicate = replace(other, origin=first.origin)
        self.assertEqual(derive((first, duplicate), {}, now), {})
        same_day = replace(other, occurred=first.occurred + 1)
        self.assertEqual(derive((first, same_day), {}, now), {})
        ages = range(0, 91, 5)
        values = [derive((first, other), {}, now + day * DAY)[TOPIC] for day in ages]
        self.assertTrue(all(v.priority == 0 for v in values))
        self.assertEqual(values[0].state, "long_term")
        self.assertEqual(values[-1].state, "faded")
        self.assertEqual(sorted([v.strength for v in values], reverse=True), [v.strength for v in values])
        gap = Knowledge("gap", 1, now, now, None, 1., "unknown", "self_report", None)
        self.assertEqual(derive((first, other), {TOPIC + "/need": gap}, now)[TOPIC].state, "active")
        self.assertEqual(derive((first, other), {TOPIC + "/need": gap}, now + 3 * DAY)[TOPIC].priority, 0.)


class NativeTests(panel.NativePanels):
    def test_mount_renewal_and_idempotent_retirement(self):
        raw = None
        first = None

        async def mount(j, thread, gate, _provider):
            nonlocal raw, first, target
            target = thread
            raw = packet(j.control.root, self.clock(), [claim(self.clock(), 4, "card")])
            first = profile(gate, thread, raw)
            with self.assertRaises(Rejected):
                apply(gate, first.permit, raw, lambda _: False)
            revision = apply(gate, first.permit, raw, first.verify)
            self.assertEqual(apply(gate, first.permit, raw, first.verify), revision)
            self.assertEqual(start(gate, first).current_facts, {})
            self.assertNotIn(ARCHIVE_MARKER, canonical(j.detail(revision)))

        async def restart(j, thread, gate, _provider):
            with self.assertRaises(Rejected):
                read(gate, first)
            fresh = profile(gate, target, raw, generation=2)
            with self.assertRaises(Rejected):
                apply(gate, fresh.permit, raw + b" ", fresh.verify)
            ref = apply(gate, fresh.permit, raw, fresh.verify)
            before = read(gate, fresh)
            self.assertEqual(before.historical[TOPIC + "/biography"][0].value, ARCHIVE_MARKER)
            retired = retire(gate, fresh.permit, ref)
            self.assertEqual(retire(gate, fresh.permit, ref), retired)
            self.assertFalse(gate.inbox.deps.valid(before.dependencies))
            with self.assertRaises(Rejected):
                read(gate, fresh)
            stale = profile(gate, target, raw, generation=3)
            with self.assertRaises(Rejected):
                apply(gate, stale.permit, raw, stale.verify)
            self.assertEqual(j.checksum(), replay(j.control).checksum())

        target = None
        self.drive(mount, **self.options(lambda: (), strict=True, dynamics=True))
        self.drive(restart, **self.options(lambda: (), strict=True, dynamics=True))

    def test_forty_three_cards_mount_as_one_receipt_with_a_partial_source_gap(self):
        async def check(j, thread, gate, _provider):
            now = self.clock()
            records = tuple(claim(now, i + 1, f"card-{i}", value=f"minimized fixture {i}")
                            for i in range(43))
            raw = packet(j.control.root, now, records)
            authorized_heads = {source_version(row) for row in records}
            mounted = profile(gate, thread, raw, source_head=authorized_heads.__contains__)
            view = start(gate, mounted)
            self.assertEqual(len(view.historical[TOPIC + "/biography"]), 43)
            receipt = canonical(j.detail(view.archive_ref))
            self.assertNotIn("minimized fixture", receipt)
            self.assertLess(len(receipt.encode()), 2000)
            authorized_heads.remove(source_version(records[17]))
            updated = read(gate, mounted)
            self.assertEqual(len(updated.historical[TOPIC + "/biography"]), 42)
            self.assertEqual(updated.unavailable, (source_version(records[17]),))
            self.assertEqual(updated.current_facts, {})
            self.assertEqual(updated.concerns[TOPIC].state, "held")
            self.assertEqual(view.archive_ref, updated.archive_ref)
            self.assertEqual(replay(self.control).checksum(), j.checksum())

        self.drive(check, **self.options(lambda: (), strict=True, dynamics=True))

    def test_archive_gaps_do_not_replace_current_self_reports(self):
        async def check(j, thread, gate, _provider):
            preference = Channel(TOPIC, "preference", "live.preference")
            records = (claim(self.clock(), 4, "card", field="preference", value="old format"),)
            raw = packet(j.control.root, self.clock(), records)
            mounted = profile(gate, thread, raw, (preference,))
            apply(gate, mounted.permit, raw, mounted.verify)
            self.assertEqual(read(gate, mounted).current_facts, {})
            await self.add(gate, thread, preference, "now annotated")
            view = read(gate, mounted)
            self.assertEqual(view.current_facts[TOPIC + "/preference"].value, "now annotated")
            self.assertIn(TOPIC + "/preference", view.conflicts)
            unavailable = replace(mounted, source_current=lambda _: False)
            view = read(gate, unavailable)
            self.assertFalse(view.historical)
            self.assertEqual(len(view.unavailable), 1)
            tampered = replace(records[0], value="different bytes at the same revision")
            self.assertNotEqual(source_version(records[0]), source_version(tampered))
            self.assertEqual(view.current_facts[TOPIC + "/preference"].value, "now annotated")
            self.clock.advance(gate.cfg.fresh_ms + 1)
            self.assertEqual(read(gate, mounted).current_facts, {})

        self.drive(check, **self.options(lambda: (), strict=True, dynamics=True))

    def test_long_term_care_uses_same_h03_and_stops_on_refusal_or_revocation(self):
        mounted = None

        async def check(j, thread, gate, provider):
            nonlocal mounted
            needed = Channel(TOPIC, "need", "live.need")
            phase = Channel(TOPIC, "phase", "live.phase")
            records = [claim(self.clock(), 23, "a"), claim(self.clock(), 4, "b")]
            raw = packet(j.control.root, self.clock(), records)
            mounted = profile(gate, thread, raw, (needed, phase))
            receipt = apply(gate, mounted.permit, raw, mounted.verify)
            board = gate.compiler.workspace
            self.assertEqual(read(gate, mounted).concerns[TOPIC].state, "long_term")
            self.assertEqual(candidates(board, self.clock()), [])
            now = self.clock()
            self.clock.advance(1)
            await self.add(gate, thread, needed, None)
            offered, = candidates(board, self.clock())
            self.assertEqual(offered["_data"]["carried"]["basis"], "migrated_current_gap")
            self.assertEqual(offered["refs"][-1], receipt)
            seen = []

            async def observe(packet, _activity, wire):
                cards = [row for row in continuity(wire).get("image_workspace", ()) if row["kind"] == KIND]
                seen.extend(cards)
                self.assertNotIn(ARCHIVE_MARKER, canonical(wire))
                return "Local review."

            for backend in gate.providers.values():
                backend.respond = observe
            self.assertTrue((await gate.submit(invoke(thread))).usable)
            card, = seen
            self.assertEqual(card["body"]["goal"], TOPIC)
            self.clock.advance(1)
            await self.add(gate, thread, phase, "declined")
            self.assertEqual(read(gate, mounted).concerns[TOPIC].state, "paused")
            self.assertFalse(candidates(board, self.clock()))
            self.clock.advance(1)
            await self.add(gate, thread, phase, "reopened")
            self.assertFalse(candidates(board, self.clock()))
            await self.add(gate, thread, needed, "same timestamp uncertainty")
            self.assertFalse(candidates(board, self.clock()))
            self.clock.advance(1)
            await self.add(gate, thread, needed, "updated uncertainty")
            self.assertEqual(len(candidates(board, self.clock())), 1)
            view = read(gate, mounted)
            retire(gate, mounted.permit, receipt)
            self.assertFalse(candidates(board, self.clock()))
            self.assertFalse(gate.inbox.deps.valid(view.dependencies))
            self.assertLess(self.clock() - now, DAY)

        self.drive(check, **self.options(lambda: (mounted,) if mounted else (), strict=True, dynamics=True))


    def test_prior_refusal_is_a_durable_decision_not_a_current_fact(self):
        raw = None
        target = None
        phase = Channel(TOPIC, "phase", "cold.phase")
        needed = Channel(TOPIC, "need", "cold.need")

        async def first(j, thread, gate, _provider):
            nonlocal raw, target
            target = thread
            now = self.clock()
            raw = packet(j.control.root, now, [claim(now, 24, "a"), claim(now, 4, "b")])
            mounted = profile(gate, target, raw, (phase, needed))
            start(gate, mounted)
            await self.add(gate, target, phase, "declined")
            self.assertEqual(read(gate, mounted).concerns[TOPIC].state, "paused")

        async def cold(j, thread, gate, _provider):
            self.clock.advance(DAY)
            mounted = profile(gate, target, raw, (phase, needed), generation=2)
            start(gate, mounted)
            await self.add(gate, target, needed, "new report on the same concern")
            view = read(gate, mounted)
            self.assertTrue(TOPIC + "/need" in view.current_facts)
            self.assertNotIn(TOPIC + "/phase", view.current_facts)
            self.assertEqual(view.concerns[TOPIC].state, "paused")
            await self.add(gate, target, phase, None, deleted=True)
            self.assertEqual(read(gate, mounted).concerns[TOPIC].state, "held")

        self.drive(first, **self.options(lambda: (), strict=True, dynamics=True))
        self.drive(cold, **self.options(lambda: (), strict=True, dynamics=True))


class PrivateShape(test_cwm_owner.PairedSources):
    def paired_report(self, segment, value, revision=1):
        j, gate = self.j, self.g
        anchor = j.emit("input.used", facts={"synthetic": True})
        native = j.emit("input.used", refs=[anchor], facts={"synthetic": True})
        obs = PairedEvent("paired.dm", segment, revision, self.now, value, "slack",
                          phase="edited" if revision > 1 else "final",
                          refs=(anchor, native), effects=(CONVERSATION,),
                          pair_digest=gate.compiler.pair_digest)
        self.runner.run(gate.inbox.receive(obs))
        return obs.id

    def test_local_archive_never_joins_private_provider_frame(self):
        with self.session() as r:
            refs = tuple(r.probe(self.path.name, field) for field in ("version", "rule"))
        self.cite(*refs)
        self.project()
        m = SourceMapping(cwm_scope.OBSERVER, cwm_scope.segment(self.tid, self.path.name),
                          self.path.name, "private", self.tid,
                          "cwm." + cwm_scope.segment(self.tid, self.path.name))
        raw = packet(self.j.control.root, self.j.clock(), [
            claim(self.j.clock(), 4, "private-fixture", field="situation")
        ])
        mounted = profile(self.g, self.tid, raw, (CwmField(TOPIC, "situation", m),))
        ref = apply(self.g, mounted.permit, raw, mounted.verify)
        view = read(self.g, mounted)
        self.assertEqual(view.current_facts[TOPIC + "/situation"].value, "local")
        self.assertEqual(view.historical[TOPIC + "/situation"][0].value, ARCHIVE_MARKER)
        self.assertNotIn(ARCHIVE_MARKER, canonical(self.j.detail(ref)))
        _, data, _ = self.packet()
        self.assertNotIn(ARCHIVE_MARKER, canonical(data))
        self.path.write_text('{"version": 2, "rule": "not-yet-reviewed"}')
        with self.session() as r:
            r.probe(self.path.name, "version")
        self.assertEqual(read(self.g, mounted).current_facts, {})

    def test_scoped_live_paired_self_report_withdraws_without_archive_fallback(self):
        j, gate = self.j, self.g
        segment = uuid4()
        current = self.paired_report(segment, "The fixture owner now prefers the annotated format.")
        binding = PairedField(TOPIC, "preference", current, "annotated format", self.now + 30000)
        raw = packet(j.control.root, self.now, [claim(self.now, 30, "prior",
                     field="preference", value="old format")])
        mounted = profile(gate, self.tid, raw, (binding,))
        view = start(gate, mounted)
        label = TOPIC + "/preference"
        self.assertEqual(view.current_facts[label].attribution, "self_report")
        self.assertEqual(view.current_facts[label].value, "annotated format")
        self.assertIn(label, view.conflicts)
        self.paired_report(segment, "The earlier self-report was superseded.", 2)
        self.assertFalse(gate.inbox.deps.valid(view.dependencies))
        view = read(gate, mounted)
        self.assertNotIn(label, view.current_facts)
        self.assertEqual(view.historical[label][0].value, "old format")

    def test_private_refusal_and_reopening_require_fresh_independent_need(self):
        gate = self.g
        now = self.now
        expires = now + 30000
        raw = packet(self.j.control.root, now, [claim(now, day, f"entry-{day}") for day in (1, 2, 5)])
        need_id = self.paired_report(uuid4(), "There is an unresolved fixture gap.")
        old_need = PairedField(TOPIC, "need", need_id, "unresolved gap", expires)
        first = profile(gate, self.tid, raw, (old_need,))
        self.assertEqual(start(gate, first).concerns[TOPIC].state, "active")

        self.now += 100
        segment = uuid4()
        refused_id = self.paired_report(segment, "Do not continue with this issue.")
        refused = PairedField(TOPIC, "phase", refused_id, "declined", expires)
        with self.assertRaises(Rejected):
            replace(refused, value="probably declined")
        second = profile(gate, self.tid, raw, (old_need, refused), generation=2)
        refusal = start(gate, second)
        self.assertEqual(refusal.concerns[TOPIC].state, "paused")

        self.now += 100
        reopened_id = self.paired_report(segment, "I am open to looking again.", 2)
        self.assertFalse(gate.inbox.deps.valid(refusal.dependencies))
        self.assertEqual(read(gate, second).concerns[TOPIC].state, "held")
        reopened = replace(refused, inbox_id=reopened_id, value="reopened")
        third = profile(gate, self.tid, raw, (old_need, reopened), generation=3)
        self.assertEqual(start(gate, third).concerns[TOPIC].state, "long_term")

        self.now += 100
        next_id = self.paired_report(uuid4(), "A new fixture gap has appeared.")
        new_need = replace(old_need, inbox_id=next_id, value="new gap")
        fourth = profile(gate, self.tid, raw, (new_need, reopened), generation=4)
        self.assertEqual(start(gate, fourth).concerns[TOPIC].state, "active")

    def test_private_h03_only_uses_separately_approved_alias(self):
        with self.session() as r:
            measured = tuple(r.probe(self.path.name, field) for field in ("version", "rule"))
        self.cite(*measured)
        self.project()
        segment = cwm_scope.segment(self.tid, self.path.name)
        m = SourceMapping(cwm_scope.OBSERVER, segment, self.path.name, "private", self.tid,
                          "cwm." + segment)
        now = self.j.clock()
        raw = packet(self.j.control.root, now, [claim(now, d, f"event-{d}") for d in (1, 2, 5)])
        mounted = profile(self.g, self.tid, raw, (CwmField(TOPIC, "need", m),))
        view = start(self.g, mounted)
        self.assertEqual(view.concerns[TOPIC].state, "active")
        self.assertFalse(candidates(self.g.compiler.workspace, now))
        allowed = False
        aliases = ((TOPIC, "Fixture review allowed"),)
        permit = ApprovedLabels(mounted, aliases, now + 10000,
            lambda p, shown, until: allowed and (p, shown, until) == (mounted.permit, aliases, now + 10000))
        with self.assertRaises(Rejected):
            start(self.g, mounted, labels=permit)
        allowed = True
        start(self.g, mounted, labels=permit)
        self.project()
        offered, = candidates(self.g.compiler.workspace, self.j.clock())
        self.assertEqual(offered["_data"]["opportunity"], "Fixture review allowed")
        compiled, data, _ = self.packet()
        cards = [card for card in data["image_workspace"] if card["kind"] == KIND]
        only, = cards
        self.assertEqual(only["body"], dict(opportunity="Fixture review allowed",
                                           source_refs=[], state="internal_assessment_only"))
        self.assertNotIn(ARCHIVE_MARKER, canonical(data))
        capability = self.g.grant.backends[compiled.envelope["provider"]]
        self.assertNotIn(ARCHIVE_MARKER, canonical(compiled.validate(capability)))
        self.assertIn(mounted.permit.fence, compiled.envelope["readset"])

        pending = list(self.g.inbox.relevant(self.tid))
        thread, _ = self.threads.get(self.tid)
        shown, _ = self.g.inbox.presentation(self.tid, [ident for ident, _ in pending], pending,
                                             revision=thread.version)
        self.j.emit("input.used", [shown], refs=[row.ref for _, row in pending])
        self.threads.transition(self.tid, thread.version, "dormant", "Await new evidence")
        self.g.compiler.workspace.refresh(reader=self.tid)
        self.assertEqual(self.g.image_cognition.idle(include_care=True), self.tid)
        active, data, _ = self.packet()
        self.assertNotIn(ARCHIVE_MARKER, canonical(data))
        self.assertIn(mounted.permit.fence, active.envelope["readset"])

        allowed = False
        self.assertEqual(candidates(self.g.compiler.workspace, self.j.clock()), [])
        self.assertFalse(self.g.compiler.workspace.alive(
            self.j.get("workspace", offered["id"]), offered["id"]))
