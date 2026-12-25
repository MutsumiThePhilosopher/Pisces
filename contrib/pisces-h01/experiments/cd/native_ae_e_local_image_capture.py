"""Check the native desktop route to an operator-owned local screenshot."""

import asyncio
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

from continuity_fixture import AsyncCase
from deep_fixture import HTTP, call as sandbox_call, chat, profile
from test_desktop_integration import call, payload

from experiments.cd.native_ae_e import APP, until
from experiments.cd.native_ae_e_browser_target_drift import input_for, text
from experiments.text_desktop.desktop import Application
from experiments.text_desktop.device_client import Client
from experiments.text_desktop.perception import view
from pisces_h01.codec import canonical
from pisces_h01.continuity.desktop_bridge import DesktopBridge, KIND, Permit, SENSOR, disable_protocol, enable_protocol
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek


TITLE = "Synthetic screenshot panel"
PAGE = f"""<!doctype html><title>{TITLE}</title><h1>{TITLE}</h1>
<canvas width="100" height="100"></canvas><script>
const ctx = document.querySelector('canvas').getContext('2d');
ctx.fillStyle = '#4630a0'; ctx.fillRect(0, 0, 100, 100);
</script>""".encode()
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class LocalImageCapture(AsyncCase):
    def exercise(self, condition):
        chromium = os.environ.get("PISCES_DESKTOP_CHROMIUM")
        self.assertTrue(chromium and Path(chromium).is_file())
        evidence = dict(condition=condition)

        async def run(journal, thread, gate, provider):
            root = self.home / "image-fixture"
            root.mkdir()
            shot = root / "private-readback.png"
            other_bytes = root / "other.received"
            routes = []

            async def serve(reader, writer):
                try:
                    request = (await reader.readline()).decode("ascii", "replace").split()
                    if len(request) < 2:
                        return
                    while (await reader.readline()).strip():
                        pass
                    routes.append(request[1])
                    header = (f"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: {len(PAGE)}\r\n"
                              "Connection: close\r\n\r\n").encode()
                    writer.write(header + PAGE)
                    await writer.drain()
                finally:
                    writer.close()
                    await writer.wait_closed()

            server = await asyncio.start_server(serve, "127.0.0.1", 0)
            url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/"
            web = Path(__file__).resolve().parents[1] / "text_desktop/web_tui.py"
            apps = (
                Application("web", (sys.executable, str(web), "--url", url, "--chromium", chromium,
                                    "--screenshot", str(shot))),
                Application("other", (sys.executable, "-u", "-c", APP, str(root / "signal"), str(other_bytes))),
            )
            active = True
            stage = 0

            enable_protocol()
            try:
                async with Client(root, apps) as desktop:
                    other = await asyncio.to_thread(desktop.open, "other")
                    await asyncio.to_thread(desktop.open, "web")

                    async def wait_for_screen(label):
                        frame = view(await asyncio.to_thread(desktop.observe))
                        return label in text(frame)

                    await until(lambda: wait_for_screen(TITLE), timeout=12)
                    bridge = DesktopBridge(gate, desktop, Permit(gate.grant.id, thread, ("web", "other")),
                                           guard=lambda: active, projector=view)

                    async def respond(calls):
                        nonlocal active, stage
                        stage += 1
                        if stage == 1:
                            return chat(tools=[call({"op": "observe"})])
                        result = payload(calls)
                        if stage == 2:
                            self.assertEqual(result["rc"], 0)
                            frame = json.loads(result["stdout"])
                            self.assertIn(TITLE, text(frame))
                            self.assertIn("F8 image", text(frame))
                            self.assertFalse(shot.exists())
                            request = input_for(frame, "F8")
                            evidence["requested"] = request
                            if condition == "stale_focus":
                                await asyncio.to_thread(desktop.switch, other)
                            if condition == "revoked":
                                active = False
                            return chat(tools=[call(request)])
                        if stage == 3:
                            evidence["tool_result"] = result
                            if result["rc"] == 0:
                                await until(lambda: wait_for_screen("image captured"))
                            return chat(tools=[call({"op": "observe"})])
                        self.assertEqual(stage, 4)
                        evidence["next_text_rc"] = result["rc"]
                        if condition == "revoked":
                            self.assertEqual(result["rc"], 125)
                        else:
                            self.assertEqual(result["rc"], 0)
                            next_frame = json.loads(result["stdout"])
                            if condition == "current":
                                self.assertIn("image captured", text(next_frame))
                            else:
                                self.assertEqual(next_frame["focus"], other)
                        return chat(tools=[sandbox_call("sandbox_job", "FINAL='Checked the local capture result.'")])

                    http = HTTP(respond)
                    gate.providers["deepseek"] = DeepSeek(provider.profile, http)
                    async with Host(gate, self.native, desktop_bridge=bridge) as host:
                        final = await host.step(thread)
                    if http.failure:
                        raise http.failure
                    self.assertEqual((final.finish, final.code, final.errors), ("local_final", 0, []))
                    evidence["model_calls"] = len(http.calls)
                    wire = canonical(http.calls)
                    sensor = [row.data["observation"]["content"] for row in journal.items("inbox").values()
                              if row.data["observation"]["source"] == SENSOR]
                    self.assertTrue(sensor)
                    for captured in [wire, *sensor]:
                        for token in ("image_url", "data:image", "iVBORw0KGgo", str(shot)):
                            self.assertNotIn(token, captured)
                    evidence["capture_bytes_in_text"] = False
                    evidence["sensor_notes"] = len(sensor)
            finally:
                disable_protocol()
                server.close()
                await server.wait_closed()

            self.assertIn("/", routes)
            observed = None
            if shot.exists():
                data = shot.read_bytes()
                self.assertEqual(data[:8], PNG_SIGNATURE)
                self.assertEqual(data[12:16], b"IHDR")
                width, height = struct.unpack(">II", data[16:24])
                observed = dict(bytes=len(data), width=width, height=height, sha256=hashlib.sha256(data).hexdigest())
            actions = [dict(ref=row.ref, state=row.data["state"], attempts=row.data["attempts"])
                       for row in journal.items("action").values() if row.data.get("capability") == KIND]
            self.assertEqual(len(actions), 3)
            self.assertTrue(all(row["attempts"] == 1 for row in actions))
            self.assertFalse(gate.ledger.pending())
            self.assertEqual(replay(self.control).checksum(), journal.checksum())
            evidence.update(screenshot=observed, actions=actions, other_input=other_bytes.stat().st_size if other_bytes.exists() else 0,
                            cold_replay=True)

        self.drive(run, profile=profile(calls=8), calls=8, options={"workspace": True})
        if output := os.environ.get("PISCES_AE_E_LOCAL_CAPTURE"):
            with Path(output).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(evidence, sort_keys=True) + "\n")

        result = evidence["tool_result"]
        if condition == "current":
            self.assertEqual(result["rc"], 0, result)
            self.assertEqual(json.loads(result["stdout"]), {"bytes": 5, "status": "sent"})
            capture = evidence["screenshot"]
            self.assertEqual((capture["width"], capture["height"]), (900, 700))
            self.assertGreater(capture["bytes"], 1000)
            self.assertEqual([action["state"] for action in evidence["actions"]], ["finished"] * 3)
        else:
            self.assertEqual(result["rc"], 125)
            self.assertIn({"stale_focus": "stale_desktop", "revoked": "revoked"}[condition], result["stderr"])
            self.assertIsNone(evidence["screenshot"])
            next_state = "failed" if condition == "revoked" else "finished"
            self.assertEqual([action["state"] for action in evidence["actions"]], ["finished", "failed", next_state])
        self.assertEqual(evidence["other_input"], 0)

    def test_current_focus(self):
        self.exercise("current")

    def test_stale_focus(self):
        self.exercise("stale_focus")

    def test_revoked(self):
        self.exercise("revoked")
