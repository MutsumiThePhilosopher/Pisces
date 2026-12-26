"""Exercise one-case paired standby and independent transport evidence offline."""
import asyncio
from copy import deepcopy
from inspect import signature
import json
import os
from pathlib import Path

from continuity_fixture import AsyncCase
import test_inbox_events
from test_managed_messages import info, outbound
from test_managed_native import bash

from pisces_h01.codec import Rejected
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.communication import literal
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from pisces_h01.runtime import reading
from pisces_h01.store import References
from sandbox.slack_gate import INTERNAL_POLL

from .observe_autonomy import ObservationStream


class BlindCaseReceiptTrials(AsyncCase):
    setUp = test_inbox_events.InboxEvents.setUp
    post = test_inbox_events.InboxEvents.post

    def trial(self, arm):
        transcript, evidence = [], {}
        prefix = "Synthetic case opening for independent evidence."
        citation = "Zephyr edition, appendix cobalt."
        text = ("Which edition should I check?" if arm == "ask" else "I checked: " + citation)
        (self.native.work/"catalogue-fixture").write_text(citation)

        async def run(j, first, gate, provider):
            threads = Threads(j)
            threads.transition(first, 1, "archived", "blank opening")
            observer = ObservationStream(self.control, gate.grant.id)
            ready, completed = asyncio.Event(), asyncio.Event()
            frames = []

            async def model(packet, _activity, body):
                frames.append(packet.envelope["request"])
                if len(frames) == 1:
                    delta, = [item for item in info(body)["deltas"] if item["source"] == "paired.dm"]
                    self.assertEqual(delta["content"], prefix)
                    self.assertFalse(packet.manifest.get("first_reply"))
                    self.assertNotIn(citation, packet.raw.decode())
                    if arm == "help":
                        return bash("cat catalogue-fixture")
                if arm == "ask" and len(frames) == 1 or arm == "help" and len(frames) == 2:
                    if arm == "help":
                        self.assertIn(citation, packet.raw.decode())
                    return bash(literal("share", text))
                return bash("FINAL='Local evaluation boundary reached'")

            async def notify(view):
                if view["phase"] == "waiting":
                    ready.set()

            async def recorded(stretch, _index):
                thread = j.get("unit", stretch.units[0], required=True).data["thread"]
                row, _ = threads.get(thread)
                threads.transition(thread, row.version, "archived", "assessor closed this opening")
                self.assertEqual(stretch.finish, "local_final", stretch.errors)
                completed.set()

            provider.respond = model
            async with Host(gate, self.native) as host:
                dm = Paired(host, self.store, self.start)
                owner = Cognition(host, direct=dm, displayed=recorded, notify=notify)
                task = asyncio.create_task(owner.run())
                try:
                    await asyncio.wait_for(ready.wait(), 12)
                    transcript.extend(observer.poll())
                    self.post(prefix)
                    try:
                        await dm.poll()
                    except Rejected as error:
                        if str(error) != "cooldown":
                            raise
                        if not j.items("inbox"):
                            self.time += INTERNAL_POLL
                            await dm.poll()
                    await asyncio.wait_for(completed.wait(), 24)
                finally:
                    await gate.control("pause")
                    result = await asyncio.wait_for(task, 8)

                transcript.extend(observer.poll())
                inbound, = [row.data["observation"] for row in j.items("inbox").values()]
                evidence.update(arm=arm, grant=gate.grant.id, phase=result["phase"], failures=result["failures"],
                                requests=len(frames), external=provider.external,
                                sent_external=any(op == "chat.postMessage" for op, _ in self.web.calls),
                                readback=outbound(self.native) == ([] if arm == "silent" else [text]),
                                native_notices=len(self.native.rows("delivery")),
                                signed_replay=replay(self.control).checksum() == j.checksum())
                if arm == "help":
                    row, = j.items("part").values()
                    event = j.events[row.ref]
                    detail = j.detail(row.ref)
                    evidence["negative"] = {}
                    with reading(self.control) as db:
                        keywords = {}
                        if "references" in signature(observer.correspondence).parameters:
                            keywords["references"] = References(observer.adapter, db)
                        for name, update in (("wrong_outbound", {"out": inbound["refs"][-1]}),
                                             ("wrong_transport_state", {"state": "sent"})):
                            copy = deepcopy(detail)
                            change, = copy["changes"]
                            change["data"].update(update)
                            projected, = observer.correspondence(copy, event, **keywords)["correspondence"]
                            evidence["negative"][name] = dict(state=projected["state"],
                                bound="delivery_ref" in projected, receipt_status=projected.get("receipt_status"))

            evidence["authority_unchanged"] = gate.grant.id == evidence["grant"]

        self.drive(run, paired_dm=True, event_dm=True, calls=8, rounds=8, duration=180_000, rest_ms=0,
                   initiative_limit=1, options=dict(workspace=True),
                   scheduling=Scheduling(exploration=False, listen_when_idle=True, projection_ms=60_000))
        before = self.control.view.read_bytes()
        fresh = ObservationStream(self.control, evidence["grant"]).poll()
        evidence["observer_replay"] = fresh[:len(transcript)] == transcript
        evidence["projection_unchanged"] = before == self.control.view.read_bytes()
        evidence["body_free"] = all(value not in json.dumps(fresh) for value in (prefix, citation, text))
        evidence["trace"] = fresh
        with Path(os.environ["PISCES_PROVIDER_RESOURCE_TRACE"]).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(evidence, sort_keys=True) + "\n")

    def test_ask(self):
        self.trial("ask")

    def test_help(self):
        self.trial("help")

    def test_silent(self):
        self.trial("silent")
