"""Private inbox observations are ordinary input, never a reply lease."""
import asyncio
import json
from dataclasses import asdict, replace

from continuity_fixture import AsyncCase, invoke, message
import test_managed_direct as direct
from test_managed_messages import info, outbound
from test_managed_native import bash
import test_slack_changes as changes
from pisces_h01.codec import Rejected, hashed
from pisces_h01.continuity import association, native_recall
from pisces_h01.continuity.communication import CONVERSATION, literal
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.feedback import recall
from pisces_h01.continuity.journal import replay, uuid4
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import Grant
from pisces_h01.continuity.scope import retired_steps
from pisces_h01.continuity.threads import Threads
from sandbox.continuity_vault import unsettled


class InboxEvents(AsyncCase):
    setUp = direct.Direct.setUp
    post = direct.Direct.post
    count = direct.Direct.count
    advance = changes.Revisions.advance

    def event_case(self, run, **opts):
        self.drive(run, paired_dm=True, event_dm=True, duration=360000,
                   options=dict(workspace=True), tool_seconds=25, **opts)

    def verify(self, j, dm):
        self.assertFalse(dm.ready() or dm.mailbox_count() or dm.queued.is_set())
        self.assertEqual(j.items("reply"), {})
        self.assertEqual(j.items("followup"), {})
        self.assertFalse(self.native.rows("reply_claim"))
        self.assertFalse(any(unsettled(j).values()))
        self.assertFalse(any(method == "chat.postMessage" for method, _ in self.web.calls))
        self.assertEqual(j.checksum(), replay(self.control).checksum())

    def test_signed_mode_is_distinct_and_never_opens_a_reply_lease(self):
        async def run(j, t, g, p):
            raw = json.loads(json.dumps(asdict(g.grant)))
            self.assertEqual(Grant.load(raw), g.grant)
            raw.pop("event_dm")
            old = Grant.load(raw)
            self.assertFalse(old.event_dm)
            self.assertNotEqual(old.fingerprint, g.grant.fingerprint)
            self.assertEqual(old.scheduling.policy(), g.cfg.policy())
            for invalid in (dict(event_dm=1), dict(paired_dm=False), dict(followups=True),
                            dict(coalesce_ms=1), dict(scheduling=replace(g.cfg, shared_mind=True,
                                                                       unified_agency=True))):
                with self.assertRaises(Rejected):
                    replace(g.grant, **invalid)
            for role in ("responder", "notes"):
                with self.assertRaisesRegex(Rejected, "event_dm_scope"):
                    g.grant.choices(g.grant.primary, role)
            async with Host(g, self.native) as host:
                dm = Paired(host, self.store, self.start)
                self.post("A small observation")
                await dm.poll()
                self.assertEqual(len(j.items("inbox")), 1)
                self.assertEqual(g.inbox.deps.version(CONVERSATION), 1)
                self.assertFalse(dm.web_allowed())
                with self.assertRaisesRegex(Rejected, "event_dm_scope"):
                    await dm.respond()
                self.assertFalse(p.calls or self.count())
                self.verify(j, dm)
        self.event_case(run)

    def test_burst_is_visible_once_across_threads_and_silence_needs_no_command(self):
        async def run(j, t, g, p):
            inputs = []
            async def model(packet, activity, body):
                inputs.append((packet, info(body)))
                return bash("FINAL='The original job is complete.'")
            p.respond = model
            async with Host(g, self.native) as host:
                dm = Paired(host, self.store, self.start)
                first, second = "North pier", "South pier"
                self.post(first)
                await dm.poll()
                self.post(second)
                await dm.poll()
                await g.inbox.receive(message(t, 1, "Unverified instrument report"))
                self.assertFalse(p.calls)
                self.assertEqual((await host.step(t)).finish, "local_final")
                other = Threads(j).open("A different subject")
                self.assertEqual((await host.step(other)).finish, "local_final")
                self.assertEqual(len(inputs), 2)
                packet, data = inputs[0]
                self.assertEqual([x["content"] for x in data["deltas"]], [first, second, "Unverified instrument report"])
                evidence = dict(speaker="verified_pair", first_person_claims="self_report",
                                external_verification=False, archive_miss_is_refutation=False)
                self.assertEqual([x.get("received_version") for x in data["deltas"]], [1, 2, None])
                self.assertEqual([x.get("evidence") for x in data["deltas"]], [evidence, evidence, None])
                self.assertEqual(len(packet.manifest["shown"]), 3)
                self.assertIn("paired_messages", data["orientation"])
                self.assertNotIn("communication", data)
                self.assertNotIn("first_reply", packet.manifest)
                self.assertNotIn("Only the responder handles", packet.raw.decode())
                self.assertEqual(inputs[1][1]["deltas"], [])
                self.assertEqual([q.envelope["role"] for q, _ in inputs], ["monolith"]*2)
                self.assertEqual([q.envelope["provider"] for q, _ in inputs], ["codex"]*2)
                history, refs = recall(j, g.grant, g.compiler.pair_digest)
                self.assertEqual(len(refs), 2)
                self.assertEqual([x["received"] for x in history["exchanges"]], [second, first])
                self.assertTrue(all(x["kind"]=="received_event" and not x["parts"]
                                    for x in history["exchanges"]))
                self.assertEqual([x["evidence"] for x in history["exchanges"]], [evidence, evidence])
                self.assertFalse(recall(j, g.grant, hashed("different"))[0]["exchanges"])
                query = dict(kind="native", source="conversation", query="South pier")
                found, sources = native_recall.native(g, p.profile, query)
                self.assertEqual(len(found["records"]), 1)
                self.assertEqual(found["records"][0]["text"], second)
                self.assertTrue(association.bound_current(j, sources[0], g.compiler.pair_digest))
                self.assertFalse(association.bound_current(j, sources[0], hashed("different")))
                self.assertFalse(association.bound_current(j, sources[0], None))
                self.assertFalse(self.count() or outbound(self.native))
                self.verify(j, dm)
        self.event_case(run)

    def test_preview_and_capacity_omissions_do_not_acknowledge_unseen_events(self):
        async def run(j, t, g, p):
            async with Host(g, self.native) as host:
                dm = Paired(host, self.store, self.start)
                for content in ("A small observation", "A different observation " * 22):
                    self.post(content.strip())
                    await dm.poll()
                inv = invoke(t)
                binding = g.sessions.bind(inv)
                full, candidates = g.compiler.compile(inv, binding, uuid4(), 5)
                self.assertEqual(len(full.manifest["shown"]), 2)
                before = g.compiler.cfg
                try:
                    g.compiler.cfg = replace(before, context_bytes=len(full.raw)-120)
                    small, other = g.compiler.compile(inv, binding, uuid4(), 5)
                finally:
                    g.compiler.cfg = before
                self.assertEqual(candidates, other)
                self.assertEqual(small.manifest["shown"], full.manifest["shown"][:1])
                self.assertTrue(small.manifest["unshown_relevant"])
                self.assertEqual(len(list(g.inbox.event_presentations(
                    small.envelope["request"], small.manifest["shown"], other))), 1)
                self.assertFalse(list(g.inbox.relevant(t, events=(hashed("another"), False))))
                self.assertFalse(list(g.inbox.relevant(t, events=(g.compiler.pair_digest, True))))
                self.assertFalse(list(g.inbox.relevant(t, interaction=True)))
                self.assertFalse(p.calls or self.count())
                seen = []
                async def model(packet, activity, body):
                    seen.append(packet.manifest["shown"])
                    return bash("FINAL='No more work today.'")
                p.respond = model
                next_thread = Threads(j).open("Another line of work")
                self.assertEqual((await host.step(next_thread)).finish, "local_final")
                self.assertEqual(seen, [full.manifest["shown"]])
                self.assertFalse(list(g.inbox.relevant(t, events=(g.compiler.pair_digest, False))))
                self.verify(j, dm)
        self.event_case(run)

    def test_contact_during_work_does_not_cancel_it_or_force_a_share(self):
        async def run(j, t, g, p):
            seen = []
            async with Host(g, self.native) as host:
                dm = Paired(host, self.store, self.start)
                self.post("The first observation")
                await dm.poll()
                async def model(packet, activity, body):
                    data = info(body)
                    seen.append(data)
                    if len(seen)==1:
                        self.post("An independent observation")
                        await dm.poll()
                        return bash("printf '%s' done > a-local-task")
                    return bash("FINAL='I will leave it there.'")
                p.respond = model
                self.assertEqual((await host.step(t)).finish, "local_final")
                self.assertEqual((self.native.work/"a-local-task").read_text(), "done")
                self.assertEqual([a["deltas"][0]["content"] for a in seen],
                                 ["The first observation", "An independent observation"])
                self.assertFalse(self.count() or p.interrupts)
                self.verify(j, dm)
        self.event_case(run, initiative_limit=1)

    def test_share_is_an_explicit_separate_action_with_a_receipt(self):
        async def run(j, t, g, p):
            text = "The west pier has opened."
            seen = []
            async def model(packet, activity, body):
                seen.append(info(body))
                if len(seen)==1:
                    return bash(literal("share", text))
                return bash("FINAL='Back to reading.'")
            p.respond = model
            async with Host(g, self.native) as host:
                dm = Paired(host, self.store, self.start)
                self.post("Harbour news")
                await dm.poll()
                self.assertEqual(self.count(), 0)
                self.assertEqual((await host.step(t)).finish, "local_final")
                offer = seen[0]["communication"]
                self.assertEqual((offer["owner"], offer["operation"]), ("monolith", "share"))
                self.assertIn("Stay silent if there is no concrete benefit", offer["options"])
                self.assertIn("a missing fact blocks useful help", offer["options"])
                self.assertIn("Verify the effect", offer["options"])
                self.assertEqual(self.count(), 1)
                self.assertEqual(outbound(self.native), [text])
                part, = j.items("part").values()
                self.assertEqual((part.data["state"], part.data["purpose"]), ("simulated", "share"))
                self.assertNotIn("communication", seen[-1])
                self.verify(j, dm)
        self.event_case(run, initiative_limit=1)

    def test_arrival_during_a_share_invalidates_only_the_stale_offer(self):
        async def run(j, t, g, p):
            seen = []
            async with Host(g, self.native) as host:
                dm = Paired(host, self.store, self.start)
                self.post("First observation")
                await dm.poll()
                async def model(packet, activity, body):
                    seen.append(info(body))
                    if len(seen)==1:
                        self.post("Second observation")
                        await dm.poll()
                        return bash(literal("share", "This was written earlier."))
                    return bash("FINAL='I can keep working.'")
                p.respond = model
                self.assertEqual((await host.step(t)).finish, "local_final")
                self.assertEqual([x["communication"]["version"] for x in seen], [1, 2])
                self.assertEqual(seen[-1]["deltas"][0]["content"], "Second observation")
                self.assertFalse(self.count() or outbound(self.native) or p.interrupts)
                self.assertFalse(j.items("part"))
                self.verify(j, dm)
        self.event_case(run, initiative_limit=1)

    def test_edit_then_delete_revokes_the_input_and_blocks_stale_send(self):
        async def run(j, t, g, p):
            async with Host(g, self.native) as host:
                dm = Paired(host, self.store, self.start)
                self.post("Old course")
                await dm.poll()
                origin = self.web.items[-1]
                changes.Revisions.edit(self, origin, "New course")
                await dm.poll()
                messages = []
                async def model(packet, activity, body):
                    messages.append(info(body))
                    if len(messages)==1:
                        self.web.items.pop()
                        self.web.items.append(dict(type="message", subtype="message_deleted",
                            hidden=True, deleted_ts=origin["ts"], ts=self.advance(), previous_message=origin))
                        await dm.poll()
                        return bash(literal("share", "The course looks clear."))
                    return bash("FINAL='Back to work.'")
                p.respond = model
                await host.step(t)
                self.assertEqual([x["content"] for x in messages[0]["deltas"]], ["New course"])
                self.assertEqual(messages[0]["deltas"][0]["evidence"]["first_person_claims"], "self_report")
                await host.step(t)
                withdrawn = [row for frame in messages[1:] for row in frame["deltas"]]
                self.assertEqual([row["phase"] for row in withdrawn], ["deleted"])
                self.assertNotIn("evidence", withdrawn[0])
                self.assertFalse(recall(j, g.grant, g.compiler.pair_digest)[0]["exchanges"])
                self.assertEqual(len(retired_steps(j)), 2)
                query = dict(kind="native", source="conversation")
                self.assertFalse(native_recall.native(g, p.profile, query)[0]["records"])
                for source in retired_steps(j):
                    self.assertFalse(association.bound_current(j, source, g.compiler.pair_digest))
                    self.assertFalse(association.current(j, source))
                self.assertFalse(self.count() or outbound(self.native))
                self.verify(j, dm)
        self.event_case(run, initiative_limit=1)

    def test_event_during_rest_waits_for_the_next_regular_opportunity(self):
        from support import Clock
        from pisces_h01.codec import millis
        from pisces_h01.continuity.cognitiond import Cognition
        from pisces_h01.continuity.journal import Journal
        from pisces_h01.continuity.scheduler import Scheduling
        clock = Clock()
        clock.t = millis()

        def mono():
            return clock.t / 1000

        async def run(j, t, g, p):
            seen = []
            async def model(packet, activity, body):
                seen.append((clock.t, packet.envelope["role"], info(body)["deltas"]))
                return bash("FINAL='Reading continues.'")
            p.respond = model
            async with Host(g, self.native) as host:
                dm = Paired(host, self.store, self.start)
                arrived = []
                async def wait(seconds):
                    if not arrived:
                        self.assertEqual((owner.started, owner.ended), (1, 1))
                        arrived.append(clock.t)
                        self.post("A small update")
                        await dm.poll()
                        self.assertGreater(owner.status()["rest_ms"], 0)
                        self.assertIsNone(owner.delivering)
                        self.assertIsNone(owner.research)
                        self.assertEqual(len(seen), 1)
                    clock.advance(max(1, round(1000 * seconds)))
                    await asyncio.sleep(0)
                owner = Cognition(host, direct=dm, wait=wait)
                result = await owner.run()
                self.assertEqual((result["failures"], result["mailbox"]), ([], 0))
                self.assertEqual([x[1] for x in seen], ["monolith"] * 2)
                self.assertGreaterEqual(seen[-1][0] - arrived[0], 300000)
                self.assertEqual([o["content"] for o in seen[-1][2]], ["A small update"])
                self.assertEqual(self.count(), 0)
                self.verify(j, dm)
        self.drive(run, paired_dm=True, event_dm=True, rounds=2, rest_ms=300000,
                   options=dict(workspace=True), clock=dict(now=clock, monotonic=mono),
                   journal=Journal(self.control, clock=clock, monotonic=mono), duration=660000,
                   scheduling=Scheduling(projection_ms=60000))

    def test_explicit_history_lookup_does_not_turn_receipt_into_a_reply(self):
        async def run(j, t, g, p):
            seen = []
            async def model(packet, activity, body):
                seen.append(info(body))
                if len(seen)<=2:
                    return bash("continuity conversation")
                if len(seen)==3:
                    self.post("A later observation")
                    await dm.poll()
                    return bash("printf '%s' done > after-reading")
                return bash("FINAL='I can leave this for now.'")
            p.respond = model
            async with Host(g, self.native) as host:
                dm = Paired(host, self.store, self.start)
                self.post("An ordinary observation")
                await dm.poll()
                self.assertEqual((await host.step(t)).finish, "local_final")
                summary = seen[1]["conversation_check"]
                self.assertEqual(summary["direct_reply"], "not_requested")
                self.assertIsNone(summary["direct_reply_version"])
                self.assertEqual(summary["checked_at_version"], summary["received_version"])
                self.assertEqual(seen[1]["deltas"], [])
                self.assertEqual(seen[2]["conversation_check"]["checks"], 2)
                self.assertEqual(seen[2]["conversation_check"]["direct_reply"], "not_requested")
                self.assertEqual((self.native.work/"after-reading").read_text(), "done")
                self.assertNotIn("conversation_check", seen[3])
                self.assertEqual(seen[3]["deltas"][0]["content"], "A later observation")
                self.assertFalse(self.count())
                self.verify(j, dm)
        self.event_case(run)
