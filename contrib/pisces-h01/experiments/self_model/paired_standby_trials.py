"""Exercise the existing authorised paired event path without model or Slack I/O."""
import asyncio
import json
import os
from pathlib import Path

from continuity_fixture import AsyncCase
import test_inbox_events
from test_managed_messages import info
from test_managed_native import bash
from test_slack_changes import Revisions

from pisces_h01.codec import Rejected
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from sandbox.slack_gate import INTERNAL_POLL

from .replay import timeline


class PairedStandby(AsyncCase):
    setUp = test_inbox_events.InboxEvents.setUp
    post = test_inbox_events.InboxEvents.post
    count = test_inbox_events.InboxEvents.count
    advance = Revisions.advance

    def exercise(self, arm):
        async def run(j, first, gate, provider):
            threads = Threads(j)
            if arm != "busy":
                threads.transition(first, 1, "archived", "empty standby")
            ready, began, release, delivered = (asyncio.Event() for _ in range(4))
            presented = []

            async def respond(packet, _activity, body):
                paired = [item for item in info(body)["deltas"] if item["source"] == "paired.dm"]
                presented.append(dict(request=packet.envelope["request"], thread=packet.envelope["thread"],
                                      role=packet.envelope["role"], shown=packet.manifest["shown"],
                                      ticket=bool(packet.manifest.get("first_reply")),
                                      phase=[x["phase"] for x in paired],
                                      provenance=[x.get("evidence", {}).get("first_person_claims") for x in paired]))
                if packet.envelope["thread"] == first:
                    began.set()
                    await release.wait()
                    return bash("printf '%s' original >> original.marker\nFINAL='Existing work complete'")
                return bash("printf '%s' paired >> paired.marker\nFINAL='Paired observation processed locally'")

            provider.respond = respond
            async with Host(gate, self.native) as host:
                dm = Paired(host, self.store, self.start)

                async def notify(view):
                    if view["phase"] == "waiting":
                        ready.set()

                async def verified(stretch, _index):
                    request, = stretch.units
                    thread = j.get("unit", request, required=True).data["thread"]
                    state, _ = threads.get(thread)
                    threads.transition(thread, state.version, "archived", "fixture acknowledged result")
                    if thread != first:
                        delivered.set()

                owner = Cognition(host, direct=dm, displayed=verified, notify=notify)
                if arm in ("deleted", "paused"):
                    self.post("One synthetic incoming observation")
                    await dm.poll()
                    if arm == "deleted":
                        origin = self.web.items.pop()
                        self.web.items.append(dict(type="message", subtype="message_deleted", hidden=True,
                                                   deleted_ts=origin["ts"], ts=self.advance(), previous_message=origin))
                        await dm.poll()
                    else:
                        await gate.control("pause")

                running = asyncio.create_task(owner.run())
                try:
                    if arm in ("idle", "busy"):
                        await asyncio.wait_for((began if arm == "busy" else ready).wait(), 14)
                        self.post("One synthetic incoming observation")
                        # The owner's collector and this fixture can poll the
                        # same synthetic clock tick. Keep one event and move
                        # the fake clock if the collector won the poll lease.
                        try:
                            await dm.poll()
                        except Rejected as error:
                            if str(error) != "cooldown":
                                raise
                            if not j.items("inbox"):
                                self.time += INTERNAL_POLL
                                await dm.poll()
                        release.set()
                        try:
                            await asyncio.wait_for(delivered.wait(), 14)
                        except TimeoutError:
                            pass  # Frozen negative result on the old scheduler.
                    elif arm == "deleted":
                        await asyncio.wait_for(ready.wait(), 14)
                finally:
                    release.set()
                    if not gate.controls.reason:
                        await gate.control("pause")
                    result = await asyncio.wait_for(running, 10)

                def read(name):
                    marker = self.native.work / name
                    return marker.read_text() if marker.exists() else None

                observed = [(ident, item) for ident, item in j.items("inbox").items()
                            if item.data["observation"]["source"] == "paired.dm"]
                accesses = [dict(source=item.ref, id=ident, presentation=access.data["request"])
                            for ident, item in observed if (access := j.get("access", "received." + ident))]
                row = dict(arm=arm, grant=gate.grant.id, phase=result["phase"], failures=result["failures"],
                           observed=[dict(id=ident, ref=item.ref, phase=item.data["observation"]["phase"])
                                     for ident, item in observed], accesses=accesses, presented=presented,
                           ordinary=read("original.marker"), paired=read("paired.marker"),
                           threads=len(j.items("thread")), permits=gate.grant.calls, used=gate.ledger.report()["used"],
                           pending=len(gate.ledger.pending()), actions=len(j.items("action")),
                           unexpected_delivery=bool(j.items("reply") or j.items("part") or self.count()),
                           external=provider.external, signed_replay=replay(self.control).checksum()==j.checksum())
                for variable, record in (("PISCES_PROVIDER_RESOURCE_TRACE", row),
                                         ("PISCES_SELF_TRACE", dict(arm=arm, events=timeline(j)))):
                    with Path(os.environ[variable]).open("a", encoding="utf-8") as stream:
                        stream.write(json.dumps(record, sort_keys=True) + "\n")

        self.drive(run, paired_dm=True, event_dm=True, duration=360_000, calls=8, rounds=8, rest_ms=0,
                   options=dict(workspace=True), scheduling=Scheduling(exploration=False, listen_when_idle=True,
                                                                         projection_ms=60_000))

    def test_idle(self):
        self.exercise("idle")

    def test_busy(self):
        self.exercise("busy")

    def test_deleted(self):
        self.exercise("deleted")

    def test_paused(self):
        self.exercise("paused")
