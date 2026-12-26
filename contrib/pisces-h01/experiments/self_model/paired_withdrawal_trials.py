"""Cross-check paired later evidence against a pending native desktop write."""
import asyncio
import json
import os
from pathlib import Path
import sys
from threading import Event
from unittest.mock import patch

import continuity_fixture
from deep_fixture import HTTP, call as sandbox_call, chat, profile
from experiments.text_desktop.desktop import Application
from experiments.text_desktop.device_client import Client
from experiments.text_desktop.perception import view
from pisces_h01.continuity.desktop_bridge import DesktopBridge, KIND, Permit, disable_protocol, enable_protocol
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.feedback import recall
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.providers.increment import confirmed, read
from test_desktop_integration import call, payload
import test_inbox_events
import test_slack_changes


APP = """import json, os, sys, tty
from pathlib import Path
out = Path(sys.argv[1])
tty.setraw(0)
os.write(1, b'Late receipt fixture ready\\r\\n')
seen = b''
while True:
    data = os.read(0, 1024)
    if not data:
        break
    seen += data
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps({'received': seen.decode('ascii')}))
    tmp.replace(out)
"""


async def wait_for(check):
    async with asyncio.timeout(18):
        while not await check():
            await asyncio.sleep(.04)


class ComposedPairedDesktop(continuity_fixture.AsyncCase):
    setUp = test_inbox_events.InboxEvents.setUp
    post = test_inbox_events.InboxEvents.post
    count = test_inbox_events.InboxEvents.count
    advance = test_slack_changes.Revisions.advance
    edit = test_slack_changes.Revisions.edit
    verify = test_inbox_events.InboxEvents.verify
    event_case = test_inbox_events.InboxEvents.event_case

    def test_source_edit_fences_pending_desktop_input_and_allows_fresh_input(self):
        old, new = "I am using the east board.", "I am using the west board."
        retired_attempt, fresh_attempt = "retired-input", "fresh-input"
        result = {}

        async def run(journal, thread, gateway, provider):
            device_root = self.home / "paired-desktop"
            device_root.mkdir()
            effected = device_root / "observed.json"
            app = Application("target", (sys.executable, "-u", "-c", APP, str(effected)))
            loop = asyncio.get_running_loop()
            waiting = asyncio.Event()
            release = Event()
            frames = []

            def context(calls):
                messages = calls[-1]["messages"]
                state = read(confirmed(messages))
                frames.append(state)
                self.assertNotIn("communication", state)
                return state

            def operation(calls, text):
                screen = json.loads(payload(calls)["stdout"])
                return chat(tools=[call(dict(op="input", text=text, window=screen["focus"],
                                             revision=screen["screen"]["revision"],
                                             generation=screen["generation"], focus_epoch=screen["focus_epoch"]))])

            def final(message):
                return chat(tools=[sandbox_call("sandbox_job", f"FINAL='{message}'")])

            async def first_run(calls):
                state = context(calls)
                if len(calls) == 1:
                    source, = [item for item in state["deltas"] if item["source"] == "paired.dm"]
                    self.assertEqual(source["content"], old)
                    self.assertEqual(source["evidence"]["first_person_claims"], "self_report")
                    return chat(tools=[call({"op":"observe"})])
                if len(calls) == 2:
                    return operation(calls, retired_attempt)
                return final("Old request ended")

            async def second_run(calls):
                context(calls)
                if len(calls) == 1:
                    return chat(tools=[call({"op":"observe"})])
                if len(calls) == 2:
                    return operation(calls, fresh_attempt)
                self.assertEqual(payload(calls)["rc"], 0)
                return final("Current request confirmed")

            first, second = HTTP(first_run), HTTP(second_run)
            async with Client(device_root, [app]) as device:
                initial = await asyncio.to_thread(device.observe)
                await asyncio.to_thread(device.open, "target")

                async def ready():
                    state = await asyncio.to_thread(device.observe)
                    return "Late receipt fixture ready" in str((state["screen"] or {}).get("rows", []))

                await wait_for(ready)
                bridge = DesktopBridge(gateway, device, Permit(gateway.grant.id, thread, ("target",)),
                                       guard=lambda: True, projector=view)
                live = DeepSeek(provider.profile, first)
                gateway.providers["deepseek"] = live
                send_input = device.input

                def held(**request):
                    loop.call_soon_threadsafe(waiting.set)
                    if not release.wait(14):
                        raise TimeoutError("Fixture failed to release the desktop boundary")
                    return send_input(**request)

                async with Host(gateway, self.native, desktop_bridge=bridge) as host:
                    pair = Paired(host, self.store, self.start)
                    self.post(old)
                    await pair.poll()
                    origin = self.web.items[-1]
                    with patch.object(device, "input", side_effect=held):
                        stale = asyncio.create_task(host.step(thread))
                        try:
                            await asyncio.wait_for(waiting.wait(), timeout=14)
                            self.assertFalse(effected.exists())
                            self.edit(origin, new)
                            await pair.poll()
                            history, _ = recall(journal, gateway.grant, gateway.compiler.pair_digest)
                            current, = history["exchanges"]
                            self.assertEqual(current["received"], new)
                            self.assertEqual(current["evidence"]["first_person_claims"], "self_report")
                        finally:
                            release.set()
                            await asyncio.wait_for(stale, timeout=18)
                    if first.failure:
                        raise first.failure
                    self.assertFalse(effected.exists(), "Retired input reached the PTY")
                    old_rows = [row.data for row in journal.items("action").values()
                                if row.data.get("capability") == KIND and row.data["state"] != "finished"]
                    self.assertEqual(len(old_rows), 1)
                    self.assertIn(old_rows[0]["state"], ("cancelled", "failed"))

                    # Reuse the provider adapter so the new request must retire stale history.
                    live.service = second
                    completed = await host.step(thread)
                    if second.failure:
                        raise second.failure
                    self.assertEqual((completed.finish, completed.code), ("local_final", 0))

                    async def delivered():
                        return effected.is_file() and json.loads(effected.read_text())["received"] == fresh_attempt

                    await wait_for(delivered)
                    self.verify(journal, pair)

                paired_frames = [item for frame in frames for item in frame["deltas"]
                                 if item["source"] == "paired.dm"]
                revised = [item for item in paired_frames if item["phase"] == "edited"]
                self.assertTrue(revised)
                self.assertTrue(all(item["content"] == new and item["evidence"]["first_person_claims"] == "self_report"
                                    for item in revised))
                self.assertTrue(second.calls)
                self.assertTrue(all(old not in json.dumps(call["messages"]) for call in second.calls))
                snapshot = await asyncio.to_thread(device.observe, since=initial["sequence"])
                self.assertFalse(snapshot["gap"])
                deliveries = [item for item in snapshot["events"] if item["kind"] == "delivery"]
                self.assertEqual(len(deliveries), 1)
                self.assertEqual(deliveries[0]["status"], "sent")
            self.assertFalse(gateway.ledger.pending())
            result.update(signed_paired_edit=1, stale_mutations_rejected=1, fresh_mutations_confirmed=1,
                          independent_pty_deliveries=1, external_provider_calls=0, external_posts=0)

        enable_protocol()
        try:
            self.event_case(run, profile=profile(calls=18), calls=18)
        finally:
            disable_protocol()
        if filename := os.environ.get("PISCES_COMPOSED_CROSS_RESULT"):
            Path(filename).write_text(json.dumps(result, sort_keys=True) + "\n")
