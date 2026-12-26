"""One synthetic Care-to-linked-task transition in the same native owner window."""
import json
from pathlib import Path
from shlex import quote
import sys
import time

from continuity_fixture import invoke
from test_managed_native import bash
from test_workspace import continuity

from experiments.personal_state import replay as panel
from ..run import Experiment, FILE, HOUR, effect_readback, historical, substitute
from pisces_h01.codec import canonical
from pisces_h01.continuity.care_candidate import KIND, REVIEW_SOURCE
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.impression_care import FIELDS, ResumeScope
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import parents, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.threads import Threads

ROOT = Path(__file__).parent
TASK = "Copy this local checklist label: evening archive"
LABEL = "evening archive"


class Transition(Experiment):
    def collect(self):
        clocks = json.loads((ROOT / "WORLDS.json").read_text())
        world = clocks["confirmation"][0]
        start = self.clock() + clocks["clock_lead_hours"] * HOUR
        selected = None
        author = None
        rows = historical(world, "a", "full")
        channels = {(topic, field): panel.Channel(topic, field, f"late.{topic}.{field}")
                    for topic in ("target", "unrelated") for field in sorted(FIELDS)}
        audit = {}

        def reviews():
            return (selected,) if selected else ()

        async def archive(j, setup, gate, _provider):
            nonlocal author
            threads = Threads(j)
            threads.transition(setup, threads.get(setup)[0].version, "archived", "Complete fixture setup")
            author = threads.open()
            for hour, topic, field, value, due in rows:
                self.clock.t = start + hour * HOUR
                await self.add(gate, author, channels[topic, field], value,
                               until=None if due is None else start + due * HOUR)
            self.assertTrue((await gate.submit(invoke(author, body="Archive intake only."))).usable)
            router = Cognition(Host(gate, self.native))
            await gate.inbox.project(router.route)
            threads.transition(author, threads.get(author)[0].version, "dormant", "Historical intake done")

        async def observe(j, setup, gate, _provider):
            nonlocal selected
            threads = Threads(j)
            threads.transition(setup, threads.get(setup)[0].version, "archived", "Complete fixture setup")
            pending = threads.open()
            threads.transition(pending, threads.get(pending)[0].version, "dormant", "Await ordinary input")
            self.clock.t = start
            selected = ResumeScope(author, panel.SUBJECT, panel.SCOPE, tuple(channels.values()))
            segment, resource = selected.coordinate()
            await gate.inbox.receive(Observation(REVIEW_SOURCE, segment, 1, self.clock(),
                canonical(selected.approval(j, 1)), "synthetic", coverage="covered",
                threads=(author,), effects=(resource,)))
            self.assertFalse(list(gate.inbox.relevant(author)))
            self.assertFalse(list(gate.inbox.relevant(pending)))
            destination = self.native.work / self.control.cfg["probe_dir"] / FILE
            destination.parent.mkdir()
            pathname = quote(str(destination.relative_to(self.native.work)))
            calls = []
            receipt = None

            async def respond(packet, _activity, wire):
                frame = continuity(wire)
                thread = packet.envelope["thread"]
                cards = [item for item in frame.get("image_workspace", ()) if item["kind"] == KIND]
                request = packet.envelope["request"]
                calls.append(dict(thread=thread, request=request, sources=packet.manifest["shown"],
                                  background_plan=packet.manifest.get("background_plan")))
                if thread == author:
                    self.assertIsNone(receipt)
                    value = substitute(cards)
                    self.assertEqual(value, ["draft", "Autumn tide cards", "South jetty insert"])
                    self.assertTrue(calls[-1]["background_plan"])
                else:
                    self.assertEqual(thread, pending)
                    self.assertIn(receipt.id, calls[-1]["sources"])
                    self.assertFalse(cards)
                    self.assertIn(TASK, json.dumps(frame["deltas"]))
                    value = ["copy", LABEL]
                payload = quote(canonical({"effect": canonical(value)}))
                return bash(f"printf %s {payload} > {pathname}\nFINAL='Fixture effect prepared.'")

            async def after_slice(stretch, _):
                nonlocal receipt
                if stretch.thread != author:
                    return
                actions, effects = effect_readback(self, destination, calls, j)
                self.assertEqual(len(actions), 1)
                self.assertEqual(len(effects), 1)
                self.assertTrue(effects[0]["bound"])
                self.assertEqual(threads.get(author)[0].data["state"], "dormant")
                audit["idle_effect"] = effects[0]
                receipt = Observation("instrument", "late.ordinary", 1, self.clock(),
                                      TASK, "synthetic", coverage="covered", threads=(pending,))
                await gate.inbox.receive(receipt)

            async def idle_wait(_delay):
                if receipt is None:
                    raise AssertionError("No initial native Care opportunity")
                # Let the normal Inbox projector admit the newly linked task.
                await owner.wait_for_event(.1)

            for provider in gate.providers.values():
                provider.respond = respond
            async with Host(gate, self.native) as host:
                owner = Cognition(host, displayed=after_slice, wait=idle_wait)
                result = await owner.run()
            self.assertEqual(result["phase"], "rounds")
            self.assertEqual([c["thread"] for c in calls], [author, pending])
            actions, effects = effect_readback(self, destination, calls[1:], j)
            self.assertEqual(len(actions), 1)
            self.assertEqual(len(effects), 1)
            self.assertEqual(effects[0]["value"], ["copy", LABEL])
            self.assertTrue(effects[0]["bound"])
            signed = j.get("inbox", receipt.id, required=True)
            links = []
            for ref, event in j.events.items():
                if event["kind"] != "thread.resumed" or event["epoch"] != j.epoch:
                    continue
                detail = j.detail(ref)
                if (signed.ref in parents(event, detail) and detail["facts"]["thread"] == pending
                        and any(c["collection"] == "thread" and c["data"]["reason"] == "linked_input"
                                for c in detail["changes"])):
                    links.append(ref)
            link, = links
            audit.update(outcome="PASS", calls=calls, ordinary_effect=effects[0],
                         same_owner=dict(grant=j.grant, epoch=j.epoch), receipt=signed.ref,
                         native_link=link, external_calls=0,
                         native_replay=replay(self.control).checksum() == j.checksum())
            self.assertTrue(audit["native_replay"])

        def options(**more):
            return dict(self.options(reviews, strict=True, dynamics=True), **more)

        self.drive(archive, **options())
        self.drive(observe, **options(rounds=2))
        return audit


if __name__ == "__main__":
    start = time.monotonic()
    experiment = Transition()
    try:
        experiment.setUp()
        result = experiment.collect()
    finally:
        experiment.doCleanups()
    result["wall_seconds"] = time.monotonic() - start
    Path(sys.argv[1]).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
