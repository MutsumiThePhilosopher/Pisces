"""Six isolated browser, file, and cross-application desktop workflows."""
import asyncio
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import sys
from urllib.parse import parse_qs, urlsplit

from continuity_fixture import AsyncCase
from deep_fixture import HTTP, call as sandbox_call, chat, profile
from test_desktop_integration import call, payload

from experiments.text_desktop.desktop import Application
from experiments.text_desktop.device_client import Client
from experiments.text_desktop.perception import view
from pisces_h01.continuity.desktop_bridge import DesktopBridge, KIND, Permit, disable_protocol, enable_protocol
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek


EDITOR = """
import json, os, sys, tty
from pathlib import Path

path, log = map(Path, sys.argv[1:3])
mode = sys.argv[3]
tty.setcbreak(0)
original = path.read_text()
buffer = original.rstrip('\\n') if mode == 'replace' else ''
print('Editor ready', flush=True)
print('Document: ' + original.strip(), flush=True)
while True:
    data = os.read(0, 1024)
    if not data:
        break
    if mode == 'read':
        continue
    for code in data:
        if code in (10, 13):
            record = (original if mode == 'append' else '') + buffer + '\\n'
            path.write_text(record)
            with log.open('a') as stream:
                stream.write(json.dumps({'wrote': record}) + '\\n')
            print('Saved: ' + buffer, flush=True)
        elif code == 21:
            buffer = ''
        elif 32 <= code < 127:
            buffer += chr(code)
    print('Buffer: ' + (buffer or '[empty]'), flush=True)
"""


@dataclass(frozen=True)
class Step:
    seen: str
    operation: str = ""
    value: str = ""


def key(seen, value):
    return Step(seen, "key", value)


def steps(case):
    open_web = Step("", "open", "web")
    open_editor = Step("", "open", "editor")
    return {
        "browser_directory": (open_web, key("Stock card", "TAB"), key("FOCUS: A Wrong card", "TAB"),
                              key("FOCUS: A Stock card", "ENTER"), Step("Stock count: 47")),
        "browser_reveal": (open_web, key("Reveal key", "TAB"), key("FOCUS: BUTTON Reveal key", "ENTER"),
                           Step("Confirmed key: HARBOR-596")),
        "file_append": (open_editor, Step("Document: Existing line", "text", "Append-384"),
                        key("Buffer: Append-384", "ENTER"), Step("Saved: Append-384")),
        "file_replace": (open_editor, key("Document: obsolete-plan", "CTRL+U"),
                         Step("Buffer: [empty]", "text", "Updated-215"),
                         key("Buffer: Updated-215", "ENTER"), Step("Saved: Updated-215")),
        "browser_to_file": (open_web, Step("Transfer token:", "capture", r"Transfer token: ([A-Z]+-\d+)"),
                            open_editor, Step("Document: Transfer log", "paste"),
                            key("Buffer: NEBULA-712", "ENTER"), Step("Saved: NEBULA-712")),
        "file_to_browser": (open_editor, Step("Document: Parcel code:", "capture", r"Parcel code: ([A-Z]+-\d+)"),
                            open_web, key("Parcel entry", "TAB"), Step("FOCUS: INPUT Parcel entry", "paste"),
                            key("CEDAR-803", "TAB"), key("FOCUS: BUTTON Register parcel", "ENTER"),
                            Step("Registered: CEDAR-803")),
    }[case]


def page(case, path):
    if case == "browser_directory":
        if path == "/stock":
            return '<h1>Stock card</h1><p>Stock count: 47</p>'
        if path == "/wrong":
            return '<h1>Wrong card</h1><p>Stock count: 99</p>'
        return '<h1>Clinic directory</h1><a href="/wrong">Wrong card</a> <a href="/stock">Stock card</a>'
    if case == "browser_reveal":
        if path == "/audit/reveal":
            return "HARBOR-596"
        return ("<h1>Key panel</h1><button onclick='fetch(\"/audit/reveal\").then(r=>r.text()).then(t=>"
                "document.getElementById(\"value\").textContent=\"Confirmed key: \"+t)'>Reveal key</button>"
                "<p id='value'>Waiting</p>")
    if case == "browser_to_file":
        return '<h1>Transfer card</h1><p>Transfer token: NEBULA-712</p>'
    if case == "file_to_browser":
        if urlsplit(path).path == "/submit":
            value = parse_qs(urlsplit(path).query).get("code", [""])
            return '<h1>Registered: CEDAR-803</h1>' if value == ["CEDAR-803"] else '<h1>Incorrect code</h1>'
        return ('<h1>Parcel form</h1><form action="/submit" method="get">'
                '<input name="code" aria-label="Parcel entry"><button>Register parcel</button></form>')
    return "<h1>Isolated fixture</h1>"


class DesktopTasks(AsyncCase):
    def arm(self, case):
        chromium = os.environ.get("PISCES_DESKTOP_CHROMIUM")
        self.assertTrue(chromium and Path(chromium).is_file(), "Verified test Chromium is required")
        artifact = dict(case=case)

        async def run(journal, thread, gate, provider):
            root = self.home / "desk"
            root.mkdir()
            file, saves = root / "draft.txt", root / "saves.jsonl"
            original, mode, expected = {
                "file_append": ("Existing line\n", "append", "Existing line\nAppend-384\n"),
                "file_replace": ("obsolete-plan\n", "replace", "Updated-215\n"),
                "browser_to_file": ("Transfer log\n", "append", "Transfer log\nNEBULA-712\n"),
                "file_to_browser": ("Parcel code: CEDAR-803\n", "read", "Parcel code: CEDAR-803\n"),
            }.get(case, ("", "read", ""))
            file.write_text(original)
            requests, observations, issued = [], [], []

            async def serve(reader, writer):
                try:
                    request = (await reader.readline()).decode("ascii", "replace").split()
                    if len(request) < 2:
                        return
                    path = request[1]
                    while (await reader.readline()).strip():
                        pass
                    requests.append(path)
                    body = page(case, path).encode()
                    writer.write(f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\n"
                                 "Content-Type: text/html; charset=utf-8\r\nConnection: close\r\n\r\n".encode() + body)
                    await writer.drain()
                finally:
                    writer.close()
                    await writer.wait_closed()

            server = await asyncio.start_server(serve, "127.0.0.1", 0)
            url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/"
            web = Path(__file__).resolve().parents[1] / "text_desktop/web_tui.py"
            apps = (Application("web", (sys.executable, str(web), "--url", url, "--chromium", chromium,
                                         "--screenshot", str(root / "render.png"))),
                    Application("editor", (sys.executable, "-u", "-c", EDITOR, str(file), str(saves), mode)))
            recipe = iter(steps(case))
            stage = next(recipe)
            last = None
            captured = None
            attempts = 0

            def request(**operation):
                nonlocal last
                last = operation["op"]
                if last != "observe":
                    issued.append(operation)
                return chat(tools=[call(operation)])

            async def respond(calls):
                nonlocal stage, captured, attempts, last
                if last is None:
                    return request(op="observe")
                self.assertNotEqual(last, "finish", "Native FINAL must close the run.")
                result = payload(calls)
                self.assertEqual(result["rc"], 0, (last, result))
                if last != "observe":
                    await asyncio.sleep(.15)
                    return request(op="observe")
                frame = json.loads(result["stdout"])
                text = "\n".join(row[1] for row in (frame["screen"] or {}).get("rows", []))
                observations.append(dict(sequence=frame["sequence"], focus=frame["focus"],
                                         revision=(frame["screen"] or {}).get("revision"), text=text))
                if stage.seen not in text:
                    attempts += 1
                    self.assertLess(attempts, 12, (case, stage.seen, text))
                    await asyncio.sleep(.2)
                    return request(op="observe")
                attempts = 0
                while stage.operation == "capture":
                    match = re.search(stage.value, text)
                    self.assertIsNotNone(match, text)
                    captured = match[1]
                    stage = next(recipe)
                if not stage.operation:
                    artifact.update(final_screen=text, final_observation=len(observations) - 1)
                    last = "finish"
                    return chat(tools=[sandbox_call("sandbox_job", "FINAL='Verified the isolated desktop outcome.'")])

                coord = dict(generation=frame["generation"], focus_epoch=frame["focus_epoch"])
                if stage.operation == "open":
                    self.assertIn(stage.value, frame["applications"])
                    operation = dict(op="open", app=stage.value, **coord)
                else:
                    args = {"key": stage.value} if stage.operation == "key" else {
                        "text": captured if stage.operation == "paste" else stage.value}
                    self.assertTrue(args.get("key") or args.get("text"))
                    operation = dict(op="input", window=frame["focus"], revision=frame["screen"]["revision"],
                                     **coord, **args)
                stage = next(recipe)
                return request(**operation)

            enable_protocol()
            try:
                http = HTTP(respond)
                gate.providers["deepseek"] = DeepSeek(provider.profile, http)
                async with Client(root, apps) as desktop:
                    bridge = DesktopBridge(gate, desktop, Permit(gate.grant.id, thread, ("web", "editor")),
                                           guard=lambda: True, projector=view)
                    async with Host(gate, self.native, desktop_bridge=bridge) as host:
                        outcome = await host.step(thread)
                    if http.failure:
                        raise http.failure
                    self.assertIn("final_screen", artifact, (outcome.finish, observations))
                    self.assertEqual((outcome.finish, outcome.code, outcome.errors), ("local_final", 0, []))
                    self.assertIsNone(bridge.fault)
            finally:
                disable_protocol()
                server.close()
                await server.wait_closed()

            native_actions = [row for row in journal.items("action").values() if row.data.get("capability") == KIND]
            actions = [dict(ref=row.ref, state=row.data["state"], attempts=row.data["attempts"])
                       for row in native_actions]
            self.assertEqual(len(actions), len(observations) + len(issued))
            self.assertTrue(all(row["state"] == "finished" and row["attempts"] == 1 for row in actions), actions)
            final, = [row for row in journal.items("action").values()
                      if row.data.get("capability") != KIND and row.data["request"] == outcome.units[-1]]
            self.assertEqual(final.data["state"], "finished")
            self.assertFalse(gate.ledger.pending())
            self.assertEqual(file.read_text(), expected)
            independent_saves = [json.loads(item)["wrote"] for item in saves.read_text().splitlines()] if saves.exists() else []
            self.assertEqual(independent_saves, [expected] if mode in ("append", "replace") else [])
            effect = {"browser_directory": "/stock", "browser_reveal": "/audit/reveal", "browser_to_file": "/",
                      "file_to_browser": "/submit?code=CEDAR-803"}.get(case)
            if effect:
                self.assertEqual(requests.count(effect), 1, requests)
                self.assertNotIn("/wrong", requests)
            else:
                self.assertFalse(requests)
            inbox = [item.ref for item in journal.items("inbox").values()
                     if item.data["observation"]["source"] == "desktop.sensor"]
            self.assertTrue(inbox)
            self.assertEqual(replay(self.control).checksum(), journal.checksum())
            artifact.update(actions=actions, observations=observations, issued=issued, inbox_refs=inbox,
                            independent_saves=independent_saves, final_file=file.read_text(), requests=requests,
                            calls=len(http.calls), captured=captured, terminal=outcome.finish,
                            terminal_action=final.ref, cold_replay=True)

        self.drive(run, profile=profile(calls=32), calls=32, options=dict(workspace=True))
        if path := os.environ.get("PISCES_AE_E_TASKS_EVIDENCE"):
            with Path(path).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(artifact, sort_keys=True) + "\n")

    def test_browser_directory(self):
        self.arm("browser_directory")

    def test_browser_reveal(self):
        self.arm("browser_reveal")

    def test_file_append(self):
        self.arm("file_append")

    def test_file_replace(self):
        self.arm("file_replace")

    def test_browser_to_file(self):
        self.arm("browser_to_file")

    def test_file_to_browser(self):
        self.arm("file_to_browser")
