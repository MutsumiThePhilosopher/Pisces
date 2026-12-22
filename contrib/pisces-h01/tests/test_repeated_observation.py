"""A change in command spelling is neither a new source nor a new observation."""
import json
from threading import RLock
from types import SimpleNamespace as NS
import unittest

from continuity_fixture import AsyncCase, invoke
import test_managed_direct as direct
from test_managed_messages import info
from test_managed_native import bash
from pisces_h01.continuity.direct import Paired
from pisces_h01 import public_read
from pisces_h01.codec import hashed
from pisces_h01.continuity.activity import recent_actions, recent_public
from pisces_h01.continuity.communication import CONVERSATION
from pisces_h01.continuity.feedback import recent_checks
from pisces_h01.continuity.journal import Record, View, replay, uuid4
from pisces_h01.continuity.repetition import repeated
from pisces_h01.continuity.scope import RETRACTIONS
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.threads import Threads
from sandbox.period_echo import verified_pair


class RepeatedResults(AsyncCase):
    setUp = direct.Direct.setUp

    def test_equal_output_different_commands_then_changed_file_and_new_thread(self):
        old, fresh = direct.nonce(16), direct.nonce(16)
        file = self.native.work / "sample.txt"
        file.write_text(old + "\n")
        seen = []

        async def scenario(j, thread, gate, provider):
            replies = iter((
                "cat sample.txt", "head -n 1 sample.txt", "FINAL='One pass.'",
                "cat sample.txt", "FINAL='Different material.'",
            ))

            async def answer(packet, activity, body):
                marker = info(body).get("repeated_observation")
                items = [m for m in packet.manifest["included"]
                         if m["kind"] == "repeated_observation"]
                seen.append((marker, items))
                return bash(next(replies))

            provider.respond = answer
            async with Host(gate, self.native) as host:
                dm = Paired(host, self.store, self.start)
                await dm.poll()
                with self.store.locked():
                    gate.compiler.pair_digest = verified_pair(
                        self.store, j.instance, self.store.verify()["binding"]
                    )
                self.assertTrue(gate.compiler.pair_digest)
                self.assertEqual((await host.step(thread)).finish, "local_final")
                file.write_text(fresh + "\n")
                other = Threads(j).open("A different inquiry")
                inv = invoke(other)
                binding = gate.sessions.bind(inv)
                full, _ = gate.compiler.compile(inv, binding, uuid4(), 5)
                for key in (CONVERSATION, RETRACTIONS):
                    self.assertIn(key, full.envelope["readset"])
                self.assertIn("repeated_observation", full.raw.decode())
                old_cfg = gate.compiler.cfg
                try:
                    gate.compiler.cfg = Scheduling(context_bytes=max(1024, len(full.raw) - 80))
                    small, _ = gate.compiler.compile(inv, binding, uuid4(), 5)
                    self.assertNotIn("repeated_observation", small.raw.decode())
                    self.assertIn(dict(kind="repeated_observation", why="capacity"),
                                  small.manifest["omitted"])
                    self.assertNotIn("repeated_observation", [i["kind"] for i in small.manifest["included"]])
                finally:
                    gate.compiler.cfg = old_cfg
                self.assertEqual((await host.step(other)).finish, "local_final")
                self.assertEqual(len(seen), 5)
                for i in (0, 1, 4):
                    self.assertEqual(seen[i], (None, []))
                for i, wake in ((2, "this_wake"), (3, "earlier_wake")):
                    marker, items = seen[i]
                    self.assertIsNotNone(marker)
                    self.assertEqual(marker["matches"], 2)
                    self.assertEqual(marker["last_check"], wake)
                    self.assertFalse(marker["same_command"])
                    self.assertEqual(len(items), 1)
                    self.assertEqual(len(items[0]["refs"]), 2)
                    for secret in (old, fresh, "sample.txt", "cat ", "head "):
                        self.assertNotIn(secret, json.dumps(marker))
                self.assertEqual(j.checksum(), replay(self.control).checksum())

        self.drive(scenario, calls=12, paired_dm=True, tool_seconds=20,
                   options={"workspace": True})

    def test_equal_observations_in_mixed_provider_input(self):
        from continuity_fixture import Provider
        from deep_fixture import HTTP, call, chat
        from pisces_h01 import library
        from pisces_h01.continuity.policy import MIXED
        from pisces_h01.continuity.providers.deepseek import DeepSeek
        from pisces_h01.continuity.providers.increment import confirmed, read
        from pisces_h01.continuity.providers.tariff import companion
        from pisces_h01.runtime import session

        flash = companion(12, "synthetic")
        memory, topic = "item" + direct.nonce(5), "topic" + direct.nonce(5)
        word = direct.nonce(8)
        directory = self.native.id / "memories"
        directory.mkdir(exist_ok=True)
        (directory / (memory + ".md")).write_text("---\ntype: memory\n---\n" + word)
        (self.native.work / "sample.txt").write_text(word + "\n")
        (self.native.id / "library" / "draft.md").rename(self.home / "original")
        with session(self.control) as r:
            r.drain()
            r.propose("entity", dict(id=topic, kind="study", label=word))
            library.offer(r, library.prepare(("An offline study of " + word + ".").encode())[0], [], 1)
        batches = (
            [call("memory_read", memory) for _ in range(2)],
            [call("world_query", topic) for _ in range(2)],
            [call("sandbox_job", "pisces-h01 shelf read 1") for _ in range(2)],
            [call("sandbox_job", line) for line in ("cat sample.txt", "head -n 1 sample.txt")],
            [call("sandbox_job", "FINAL='Done.'")],
        )
        seen = []

        def respond(calls):
            state = read(confirmed(calls[-1]["messages"]))
            hint = state.get("repeated_observation")
            if hint:
                self.assertNotIn(word, json.dumps(hint))
                self.assertNotIn(topic, json.dumps(hint))
                self.assertNotIn(memory, json.dumps(hint))
                self.assertEqual(hint["last_check"], "this_wake")
                self.assertEqual(hint["matches"], 2)
            seen.append(hint and hint["kind"])
            return chat(tools=batches[len(calls) - 1])

        async def scenario(j, thread, gate, provider):
            wire = HTTP(respond)
            gate.providers["deepseek"] = DeepSeek(flash, wire)
            async with Host(gate, self.native) as host:
                dm = Paired(host, self.store, self.start)
                await dm.poll()
                with self.store.locked():
                    gate.compiler.pair_digest = verified_pair(
                        self.store, j.instance, self.store.verify()["binding"]
                    )
                gate.sessions.bind(invoke(thread, preferred_backend="deepseek"))
                result = await host.step(thread)
                if wire.failure:
                    raise wire.failure
                self.assertEqual(seen, [None, "memory_read", "world_query", "shelf_pages", "stdout"])
                self.assertEqual(result.finish, "local_final")
                self.assertEqual(j.checksum(), replay(self.control).checksum())

        self.drive(scenario, calls=12, paired_dm=True, policy_version=MIXED,
                   scheduling=Scheduling(image_cognition=True), extra=(Provider(flash),),
                   options=dict(workspace=True, local_read_trials=True), tool_seconds=20,
                   inactivity_ms=120000, initiative_limit=2, duration=360000)


class Generality(unittest.TestCase):
    """Use the journal's real record layout, with invented values and no content lookup."""

    def setUp(self):
        ctrl = NS(root="initial", identity=NS(name="pisces"), cfg={"identity_scope": "single_user"})
        self.j = View(ctrl)
        self.j._mutex = RLock()
        self.j.boot, self.j.epoch, self.j.grant = "boot", 9, "grant"
        self.grant = NS(id="grant", paired_dm=True, web_reads=True)
        self.inv = NS(role="monolith", thread="new", segment="current")
        self.backend = NS(domains=("synthetic",))
        self.n = 0

    def add(self, name="read", value="entry", **fields):
        self.n += 1
        j, seq = self.j, self.n
        request, ref = f"request-{seq}", f"action-{seq}"
        common = dict(epoch=j.epoch, grant=j.grant, request=request, thread=f"thread-{seq}",
                      role="monolith", revision=seq)
        job = dict(common, state="finished", rc=0, code=hashed(name), result=hashed(value),
                   capability="staged_local", sizes={"stdout": 20, "truncated": False},
                   observed_output=hashed(value))
        job.update(fields)
        unit = dict(common, state="completed", segment=f"wake-{seq}", manifest={"read_test": False})
        j.records["unit", request] = Record(1, request, ("synthetic",), unit)
        j.records["action", ref] = Record(1, ref, ("synthetic",), job)
        parents = [e["read"]["ref"] for e in job.get("effects", []) if "read" in e]
        j.events[ref] = dict(seq=seq, boot=j.boot, epoch=j.epoch, grant=j.grant,
                             kind="action.terminal", refs=parents)
        return job

    def summary(self, **kw):
        return repeated(self.j, self.grant, self.inv, self.backend, public=kw.get("public", True))

    def marker(self):
        return self.summary()[0]

    def test_check_of_earlier_terminal_reply_does_not_cover_a_new_arrival(self):
        from pisces_h01.codec import key

        j = self.j
        self.grant.purpose = "synthetic"
        domain = ("synthetic",)
        ticket = dict(real=False, address="pair")
        previous = dict(version=1, state="simulated", source="event", segment="old", ticket=ticket)
        j.records["stream", key("segment", "paired.dm", "old")] = Record(
            1, "source", domain, dict(id="event", phase="final"))
        j.records["reply", "old"] = Record(1, "receipt", domain, previous)
        j.records["reply", "fresh"] = Record(1, "pending", domain, dict(
            version=2, state="queued", source="new", segment="fresh", ticket=ticket))
        self.add(conversation_check=dict(reply="old", receipt="receipt", version=2))
        j.events["action-1"]["refs"].append("receipt")

        marker, refs, _ = recent_checks(
            j, self.grant, self.inv, hashed("pair"), self.backend, 2,
            workset_change=dict(previous=1, current=2))
        self.assertEqual((marker["checked_at_version"], marker["direct_reply_version"]), (2, 1))
        self.assertNotIn("workset_change", marker)
        self.assertNotIn("predates", marker["scope"])
        self.assertEqual(refs, ["receipt", "action-1"])
        self.assertIsNone(recent_checks(j, self.grant, self.inv, hashed("pair"), self.backend, 3))

    def test_interleaved_sources_cannot_hide_a_new_version(self):
        for kind in ("memory_read", "world_query"):
            with self.subTest(kind=kind):
                self.add("first", capability=kind)
                self.add("second", capability=kind)
                self.assertIsNone(self.summary())
                self.add("first", capability=kind)
                self.assertEqual(self.marker()["kind"], kind)
                self.assertTrue(self.marker()["same_command"])
                self.assertEqual(self.marker()["matches"], 2)
                self.add("first", "new", capability=kind)
                self.assertIsNone(self.summary())
                self.add("first", capability=kind)
                self.assertIsNone(self.summary())

    def test_distinct_work_and_history_queries_can_return_identical_text(self):
        for kind in ("work_read", "history"):
            self.add("first", activity={"kind": kind})
            self.add("second", activity={"kind": kind})
            self.assertIsNone(self.summary())
            self.add("first", activity={"kind": kind})
            self.assertEqual(self.marker()["matches"], 2)

    def test_draft_evidence_outranks_changing_offer_numbers(self):
        def read(n, draft, page=1, span=2):
            note = dict(kind="shelf_pages", draft=hashed(draft), edition=hashed(n),
                        pages=[page], ranges=[[0, span, hashed([draft, span])]])
            self.add(str(n), value=str(n), activity=note)

        read(11, "draft")
        read(23, "draft")
        self.assertEqual(self.marker()["matches"], 2)
        self.assertFalse(self.marker()["same_command"])
        read(24, "draft", page=2)
        self.assertIsNone(self.summary())
        read(25, "draft", span=3)
        self.assertIsNone(self.summary())
        read(26, "changed")
        self.assertIsNone(self.summary())
        read(27, "draft")
        self.assertIsNone(self.summary())
        read(28, "another draft", page=2)
        read(29, "draft")
        self.assertIsNone(self.summary())

    def test_only_confirmed_equal_pages_for_the_same_public_request(self):
        def web(query, body, failure=None):
            read = dict(ref=uuid4(), value=hashed(body))
            if failure:
                read.update(failure=failure, value=hashed(public_read.failure(failure)))
            return dict(operation="web", intent=hashed(query), receipt=hashed(read), read=read)

        self.add(effects=[web("q1", "body")])
        self.add(effects=[web("q2", "body")])
        self.assertIsNone(self.summary())
        self.add(effects=[web("q1", "body")])
        marker, refs, _ = self.summary()
        self.assertEqual(marker["kind"], "public_read")
        self.assertEqual(len(set(refs)), 4)
        self.assertNotIn("body", json.dumps(marker))
        self.assertIsNone(self.summary(public=False))
        self.grant.web_reads = False
        self.assertIsNone(self.summary())
        self.grant.web_reads = True
        self.add(effects=[web("q1", "different")])
        self.assertIsNone(self.summary())
        self.add(effects=[web("q1", "different"), web("q2", None, "timeout")])
        self.assertIsNone(self.summary())
        self.add(effects=[web("q1", "different")])
        self.assertIsNone(self.summary())
        self.add(effects=[web("q1", "different")])
        self.j.events[f"action-{self.n}"]["refs"].clear()
        self.assertIsNone(self.summary())
        self.add(effects=[web("q1", "body")])
        self.add(effects=[web("q1", "changed"), web("q2", "body")])
        self.add(effects=[web("q1", "body")])
        self.assertIsNone(self.summary())

    def test_invalid_or_mixed_evidence_cannot_be_a_shortcut(self):
        for change in (
                dict(state="failed"), dict(state="cancelled"), dict(state="unknown"), dict(rc=1),
                dict(partial=True), dict(pending={"effect": 1}), dict(refusals=["denied"]),
                dict(entries=[{}]), dict(published=[{}]), dict(effects=[{"operation": "append"}]),
                dict(effects=[{"operation": "slack"}]), dict(sizes={"truncated": True}),
                dict(observed_output=None), dict(observed_output="malformed"), dict(result=None),
                dict(conversation_check={"version": 1}), dict(activity={"kind": "conversation_history"}),
                dict(activity=dict(kind="shelf_pages", pages=[1], ranges=[[0, 3]])),
                dict(capability="other"), dict(grant="old"), dict(epoch=8)):
            with self.subTest(change=change):
                self.add()
                self.add(**change)
                self.assertIsNone(self.summary())
                self.add()
                self.assertIsNone(self.summary())

    def test_legacy_or_incomplete_rows_only_omit_the_hint(self):
        for part, key, value in (
                ("unit", "revision", None), ("unit", "manifest", None), ("unit", "request", "other"),
                ("job", "epoch", None), ("job", "grant", None), ("job", "request", None),
                ("job", "thread", None), ("job", "role", None),
                ("job", "activity", 1), ("job", "sizes", None), ("job", "explicit", "invalid"),
                ("event", "grant", "other"), ("event", "epoch", 3), ("event", "kind", "action.running")):
            with self.subTest(part=part, key=key):
                self.add()
                job = self.add()
                unit = self.j.records["unit", f"request-{self.n}"].data
                event = self.j.events[f"action-{self.n}"]
                item = dict(unit=unit, job=job, event=event)[part]
                if value is None:
                    item.pop(key)
                else:
                    item[key] = value
                self.assertIsNone(self.summary())

    def test_partial_receipt_separates_counted_runs_even_when_output_matches(self):
        for field in ("epoch", "grant", "role", "request", "thread"):
            with self.subTest(field=field):
                self.add()
                self.add()
                boundary = self.add()
                boundary.pop(field)
                self.add()
                self.assertEqual([r.ref for r in recent_actions(self.j, self.grant)],
                                 [f"action-{self.n}"])
                self.assertIsNone(self.summary())
                self.add()
                self.assertEqual(self.marker()["matches"], 2)
                self.assertNotIn(field, boundary)

    def test_incomplete_optional_evidence_never_establishes_a_read(self):
        self.grant.purpose = "test"
        for check in (1, {"reply": "reply"}, {"version": 1}, {"version": 1, "reply": "reply"},
                      {"version": 1, "receipt": "ref"}, {"version": 1, "reply": [], "receipt": "ref"}):
            with self.subTest(check=check):
                self.add(conversation_check=check, effects=[{}])
                self.assertIsNone(recent_checks(self.j, self.grant, self.inv, hashed("pair"),
                                                self.backend, 1))
                self.assertIsNone(recent_public(self.j, self.grant, self.inv, self.backend))

    def test_window_scope_and_source_revision(self):
        for _ in range(65):
            self.add()
        marker, refs, domains = self.summary()
        self.assertEqual((marker["matches"], len(refs), domains), (32, 32, ["synthetic"]))
        self.assertNotIn(hashed("read"), json.dumps(marker))
        for obj, attr, value in ((self.grant, "id", "other"), (self.grant, "paired_dm", False),
                                 (self.j.control.identity, "name", "other"), (self.j, "boot", "new"),
                                 (self.backend, "domains", ()), (self.inv, "role", "responder")):
            old = getattr(obj, attr)
            setattr(obj, attr, value)
            self.assertIsNone(self.summary())
            setattr(obj, attr, old)
        self.j.records["followup", self.inv.thread] = Record(1, "follow", (), {})
        self.assertIsNone(self.summary())
        del self.j.records["followup", self.inv.thread]
        for key in (CONVERSATION, RETRACTIONS):
            self.j.records["dependency", key] = Record(1, f"action-{self.n}", (), {})
            self.assertIsNone(self.summary())
            self.add()
            self.assertIsNone(self.summary())
            self.add()
            self.assertEqual(self.marker()["matches"], 2)
        unit = self.j.records["unit", f"request-{self.n}"].data
        unit["manifest"]["read_test"] = True
        self.assertIsNone(self.summary())
        unit["manifest"]["read_test"] = False
        unit["state"] = "rejected"
        self.assertIsNone(self.summary())
