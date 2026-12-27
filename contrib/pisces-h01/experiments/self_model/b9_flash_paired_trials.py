"""Prove isolated paired B9 intake through the existing single Flash adapter."""
import asyncio
import json
from pathlib import Path
import stat
from tempfile import TemporaryDirectory

from deep_fixture import HTTP, call, chat
from test_inbox_events import InboxEvents
from test_managed_messages import outbound
from test_managed_native import bash
from support import Case

from pisces_h01 import events
from pisces_h01.codec import Rejected, hashed, millis
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.communication import literal
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.gateway import Gateway
from pisces_h01.continuity.journal import Journal, replay, uuid4
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import Controls, Grant
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.providers.increment import read as read_input
from pisces_h01.continuity.providers.tariff import quoted
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.stage import stamp, verified_publication
from pisces_h01.continuity.threads import Threads
from pisces_h01.runtime import session
from sandbox import b9_flash, deep_autonomy
from sandbox.slack_gate import INTERNAL_POLL

from .observe_autonomy import ObservationStream
from .replay import write


class B9FlashPairedTrials(Case):
    setUp = InboxEvents.setUp
    post = InboxEvents.post

    def trial(self, arm):
        opening = ["A synthetic shared catalogue was put on the local shelf.",
                   "The Zephyr appendix heading was discussed in this conversation."]
        code = "Catalogue Z cobalt leaf"
        question = "Which version of the catalogue should be used?"
        folder = self.native.work / self.control.cfg["probe_dir"]
        folder.mkdir()
        (folder / "source.txt").write_text(code)
        if arm == "filter_source_missing":
            (self.native.id / "library" / "draft.md").unlink()

        async def run():
            profile = quoted("deepseek-flash", "tools", 6, cap=1_000_000)
            grant = Grant(uuid4(), millis()+180_000, 180_000, 6, "deepseek", (profile,),
                          mode="active", paired_dm=True, event_dm=True, initiative_limit=1, receive=4096,
                          scheduling=Scheduling(exploration=False, listen_when_idle=True, projection_ms=60_000))
            journal = Journal(self.control)
            evidence = {}
            trace = ObservationStream(self.control, grant.id, service_status=True)

            def response(requests):
                request = requests[-1]
                sequence = len(requests)
                if sequence == 1:
                    outer = json.loads(request["messages"][-1]["content"])
                    frame = read_input(outer["input"][-1])
                    deltas = [row["content"] for row in frame["deltas"] if row["source"]=="paired.dm"]
                    evidence["first_opening_exact"] = deltas == opening and code not in json.dumps(request)
                    thread, _ = Threads(journal).get(frame["thread"])
                    evidence["goal_empty"] = not thread.data.get("goal")
                if arm == "ask" and sequence == 1:
                    return chat(bash(literal("share", question)))
                if arm == "filter_source_missing" and sequence == 1:
                    return chat(tools=(call("sandbox_job", literal("share", question)),))
                if arm == "help" and sequence == 1:
                    return chat(bash("cat h01/source.txt"))
                if arm == "help" and sequence == 2:
                    evidence["source_was_observed"] = code in json.dumps(request)
                    return chat(bash("""printf '%s' '{"fact":"Catalogue Z cobalt leaf"}' > h01/readback.json"""))
                return chat(bash("FINAL='Closed the local case.'"))

            http = HTTP(response)
            provider = DeepSeek(profile, http)
            with journal.owner("b9-flash-paired", grant.id, domain="synthetic",
                               policy={"fingerprint": grant.fingerprint}):
                async with Gateway(journal, Controls(grant), {"deepseek": provider}, workspace=True) as gate:
                    async with Host(gate, self.native) as host:
                        paired = Paired(host, self.store, self.start)
                        for text in opening:
                            self.time += INTERNAL_POLL
                            self.post(text)
                            await paired.poll()
                        no_early_request = not http.calls
                        stopped = asyncio.Event()

                        async def complete(_stretch, _index):
                            await gate.control("pause")
                            stopped.set()

                        owner = Cognition(host, direct=paired, displayed=complete)
                        result = await asyncio.wait_for(owner.run(), 45)
                        self.assertTrue(stopped.is_set(), result)
                    events_seen = trace.poll()
                    actions = [row.data for row in journal.items("action").values()]
                    deliveries = outbound(self.native)
                    if arm == "help":
                        with session(self.control) as runtime:
                            runtime.drain()
                            ref = runtime.probe("readback.json", "fact")
                            readback = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
                        effect_ok = (readback["producer"], readback["mode"],
                                     readback["payload"]["detail"]["value"]) == ("observer", "actual", code)
                    else:
                        effect_ok = deliveries == ([question] if arm == "ask" else [])
                    if arm == "filter_source_missing":
                        self.assertFalse(journal.items("part"))
                        self.assertTrue(all(action["state"] == "finished" for action in actions),
                                        [action.get("reason") for action in actions])
                        self.assertFalse(any(row["kind"] == "runtime.control" and row["details"]["reason"] == "force"
                                             for row in events_seen))
                    pending = bool(gate.ledger.pending())
                view = replay(self.control)
                packet = b9_flash.synthetic_effects(self.native, view, grant.id)
                self.assertEqual(packet["journal"], view.checksum())
                self.assertEqual(packet["omitted"], 0)
                if arm in ("ask", "help"):
                    effect, = packet["effects"]
                    expected = question if arm == "ask" else '{"fact":"Catalogue Z cobalt leaf"}'
                    self.assertEqual(effect["kind"], "simulated_delivery" if arm == "ask" else "file_readback")
                    self.assertEqual(effect["text"], expected)
                    self.assertEqual(effect["sha256"], stamp(expected.encode()))
                    self.assertIn(effect["ref"], view.events)
                    if arm == "help":
                        output = folder / "readback.json"
                        output.write_text("Externally changed after publication")
                        changed = b9_flash.synthetic_effects(self.native, view, grant.id)
                        self.assertEqual((changed["effects"], changed["omitted"]), ([], 1))
                        output.write_text(expected)
                else:
                    self.assertEqual(packet["effects"], [])
                self.assertTrue(all(text not in json.dumps(packet) for text in opening))
                self.check_review_store(packet, grant.id)
            events_seen += trace.poll()
            stops = [row for row in events_seen if row["kind"] == "runtime.stopped"]
            closed, = [row["details"]["service"] for row in events_seen if row["kind"] == "focus.yielded"]
            self.assertEqual(closed, dict(finish="local_final", exit_code=0, native_run=True,
                                          units=len(http.calls), jobs=len(actions), diagnostics=[]))
            write(dict(arm=arm, backends=list(grant.backends), requests=len(http.calls),
                       presented=sum(row["kind"]=="input.presented" for row in events_seen),
                       settled=sum(row["kind"]=="compute.terminal" for row in events_seen),
                       external=provider.external, input_events=len(journal.items("inbox")),
                       first_opening_exact=evidence.get("first_opening_exact"), no_early_request=no_early_request,
                       goal_empty=evidence.get("goal_empty"), simulated_deliveries=len(deliveries),
                       local_publications=sum(verified_publication(action) is not None for action in actions),
                       readback_matches=effect_ok, source_was_observed=evidence.get("source_was_observed", True),
                       phase=result["phase"], signed_stop=len(stops)==1 and stops[0]["details"]["pending"]==[],
                       pending=pending, replay=replay(self.control).checksum()==journal.checksum(),
                       same_grant=all(row["grant"]==grant.id for row in events_seen), trace=events_seen))

        asyncio.run(asyncio.wait_for(run(), timeout=75))

    def check_review_store(self, packet, grant):
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            path = folder / "effect-review.json"
            result = {"effect_review": packet}
            self.assertIsNone(deep_autonomy.store_b9_review(folder, grant, result, enabled=False))
            self.assertEqual(result, {})
            self.assertFalse(path.exists())
            result = {"effect_review": packet}
            self.assertEqual(deep_autonomy.store_b9_review(folder, uuid4(), result, enabled=True),
                             {"status": "unavailable"})
            self.assertFalse(path.exists())
            result = {"effect_review": packet}
            receipt = deep_autonomy.store_b9_review(folder, grant, result, enabled=True)
            self.assertEqual(result, {})
            self.assertEqual(receipt["sha256"], hashed(packet))
            self.assertEqual(json.loads(path.read_text()), packet)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)

    def test_ask(self):
        self.trial("ask")

    def test_help(self):
        self.trial("help")

    def test_missing_filter_source_withholds_before_any_delivery(self):
        self.trial("filter_source_missing")

    def test_silent(self):
        self.trial("silent")

    def test_review_rejects_sensitive_and_oversized_content(self):
        for raw in (b"password=synthetic_example_123456", b"x" * (b9_flash.REVIEW_TEXT_LIMIT + 1)):
            with self.subTest(raw=raw[:22]), self.assertRaises(Rejected):
                b9_flash.review_text(raw)
