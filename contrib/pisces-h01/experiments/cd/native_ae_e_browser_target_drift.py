"""Visible Chromium target changes through the native desktop tool and Broker."""

import asyncio
import json
import os
from pathlib import Path
import sys

from continuity_fixture import AsyncCase
from deep_fixture import HTTP, call as sandbox_call, chat, profile
from test_desktop_integration import call, payload

from experiments.cd.native_ae_e import until
from experiments.text_desktop.desktop import Application
from experiments.text_desktop.device_client import Client
from experiments.text_desktop.perception import view
from pisces_h01 import events
from pisces_h01.codec import canonical
from pisces_h01.continuity.desktop_bridge import DesktopBridge, KIND, Permit, disable_protocol, enable_protocol
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek


PAGE = """<!doctype html><title>Local parcel directory</title>
<h1>Local parcel directory</h1><p id="phase">Initial directory</p>
<button id="first" data-route="atlas">Register Atlas</button><p id="status">Ready</p>
<script>
let active = 'stable';
const first = document.querySelector('#first');
const activate = e => fetch('/record/' + e.currentTarget.dataset.route, {method: 'POST'})
  .then(r => r.text()).then(t => document.querySelector('#status').textContent = t);
first.addEventListener('click', activate);
setInterval(async () => {
  const next = await fetch('/stage', {cache: 'no-store'}).then(r => r.text());
  if (next === active) return;
  active = next;
  document.querySelector('#phase').textContent = 'Directory revised';
  first.dataset.route = 'birch';
  first.textContent = next === 'ambiguous' ? 'Register Atlas' : 'Preview Birch';
  if (next === 'relabel' || next === 'ambiguous') {
    const second = document.createElement('button');
    second.textContent = 'Register Atlas';
    second.dataset.route = 'atlas';
    second.addEventListener('click', activate);
    first.after(second);
  }
}, 150);
</script>"""

TARGET = 'button "Register Atlas"'


def text(frame):
    return "\n".join(row[1] for row in (frame["screen"] or {}).get("rows", []))


def input_for(frame, key):
    return dict(op="input", key=key, window=frame["focus"], generation=frame["generation"],
                focus_epoch=frame["focus_epoch"], revision=frame["screen"]["revision"])


class BrowserTargetDrift(AsyncCase):
    def exercise(self, scenario):
        chromium = os.environ.get("PISCES_DESKTOP_CHROMIUM")
        self.assertTrue(chromium and Path(chromium).is_file())
        progress = {"scenario": scenario, "frames": [], "tools": [], "http_effects": []}

        async def run(journal, thread, gate, provider):
            probe_dir = self.native.work / self.control.cfg["probe_dir"]
            probe_dir.mkdir()
            audit = probe_dir / "browser-audit.json"
            counts = dict(atlas=0, birch=0)
            audit.write_text(canonical(counts))
            stage = "stable"

            async def serve(reader, writer):
                try:
                    request = (await reader.readline()).decode("ascii", "replace").split()
                    if len(request) < 2:
                        return
                    method, path = request[:2]
                    while (await reader.readline()).strip():
                        pass
                    content_type = "text/plain"
                    if path == "/":
                        body = PAGE
                        content_type = "text/html"
                    elif path == "/stage":
                        body = stage
                    elif method == "POST" and path in ("/record/atlas", "/record/birch"):
                        route = path.rsplit("/", 1)[1]
                        counts[route] += 1
                        progress["http_effects"].append(path)
                        audit.write_text(canonical(counts))
                        body = f"Recorded: {route.title()}"
                    else:
                        body = "No fixture operation"
                    data = body.encode()
                    writer.write(f"HTTP/1.1 200 OK\r\nContent-Length: {len(data)}\r\n"
                                 f"Content-Type: {content_type}; charset=utf-8\r\nCache-Control: no-store\r\n"
                                 "Connection: close\r\n\r\n".encode() + data)
                    await writer.drain()
                finally:
                    writer.close()
                    await writer.wait_closed()

            root = self.home / "browser-drift"
            root.mkdir()
            web = Path(__file__).resolve().parents[1] / "text_desktop/web_tui.py"
            server = await asyncio.start_server(serve, "127.0.0.1", 0)
            url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/"
            apps = [Application("web", (sys.executable, str(web), "--url", url, "--chromium", chromium,
                                        "--screenshot", str(root / "render.png")))]
            latest = "start"
            initial = None

            def request(label, operation):
                nonlocal latest
                latest = label
                tool = call(operation)
                progress["tools"].append(dict(label=label, call=tool["id"], operation=operation))
                return chat(tools=[tool])

            def finish(outcome):
                nonlocal latest
                latest = "done"
                progress["outcome"] = outcome
                return chat(tools=[sandbox_call("sandbox_job", "FINAL='Completed the local directory review.'")])

            enable_protocol()
            try:
                async with Client(root, apps) as desktop:
                    window = await asyncio.to_thread(desktop.open, "web")

                    async def screen_with(marker):
                        state = await asyncio.to_thread(desktop.observe)
                        return state if marker in text(view(state)) else None

                    opened = await until(lambda: screen_with(TARGET), timeout=12)
                    tab = input_for(opened, "TAB")
                    del tab["op"]
                    await asyncio.to_thread(desktop.input, **tab)
                    await until(lambda: screen_with("FOCUS: BUTTON Register Atlas"))

                    async def changed_inbox(old):
                        for row in journal.items("inbox").values():
                            item = row.data["observation"]
                            if item["source"] == "desktop.sensor":
                                body = json.loads(item["content"])
                                if (body["kind"] == "screen" and body["window"] == window
                                        and body["revision"] > old["screen"]["revision"]):
                                    self.assertEqual(item["threads"], [thread])
                                    return row.ref

                    async def respond(calls):
                        nonlocal stage, initial
                        if latest == "start":
                            return request("initial", dict(op="observe"))
                        self.assertNotEqual(latest, "done")
                        raw = payload(calls)
                        progress["tools"][-1]["rc"] = raw["rc"]
                        if latest == "early_enter" and scenario != "stable":
                            self.assertEqual(raw["rc"], 125)
                            progress["stale_error"] = raw["stderr"]
                            self.assertFalse(progress["http_effects"])
                            return request("revised", dict(op="observe"))
                        self.assertEqual(raw["rc"], 0, (latest, raw))
                        if latest in ("early_enter", "fresh_enter"):
                            await until(lambda: screen_with("Recorded: Atlas"))
                            return request("confirmed", dict(op="observe"))
                        if latest == "tab":
                            await until(lambda: screen_with("FOCUS: BUTTON Register Atlas"))
                            return request("targeted", dict(op="observe"))
                        frame = json.loads(raw["stdout"])
                        progress["frames"].append(dict(label=latest, focus=frame["focus"], epoch=frame["focus_epoch"],
                                                       generation=frame["generation"], revision=frame["screen"]["revision"],
                                                       text=text(frame)))
                        if latest == "initial":
                            initial = frame
                            self.assertIn("FOCUS: BUTTON Register Atlas", text(frame))
                            self.assertEqual(text(frame).count(TARGET), 1)
                            if scenario != "stable":
                                held_calls = len(calls)
                                stage = scenario
                                new = await until(lambda: screen_with("Directory revised"))
                                self.assertEqual((new["focus"], new["focus_epoch"], new["generation"]),
                                                 (frame["focus"], frame["focus_epoch"], frame["generation"]))
                                self.assertGreater(new["screen"]["revision"], frame["screen"]["revision"])
                                progress["inbox_before_action"] = await until(lambda: changed_inbox(frame))
                                self.assertEqual(len(calls), held_calls)
                            return request("early_enter", input_for(frame, "ENTER"))
                        if latest == "revised":
                            self.assertIn("Directory revised", text(frame))
                            self.assertGreater(frame["screen"]["revision"], initial["screen"]["revision"])
                            count = text(frame).count(TARGET)
                            self.assertEqual(count, {"relabel": 1, "removed": 0, "ambiguous": 2}[scenario])
                            if count != 1:
                                return finish("hold")
                            self.assertIn("FOCUS: BUTTON Preview Birch", text(frame))
                            return request("tab", input_for(frame, "TAB"))
                        if latest == "targeted":
                            self.assertIn("FOCUS: BUTTON Register Atlas", text(frame))
                            return request("fresh_enter", input_for(frame, "ENTER"))
                        self.assertEqual(latest, "confirmed")
                        self.assertIn("Recorded: Atlas", text(frame))
                        return finish("atlas")

                    http = HTTP(respond)
                    gate.providers["deepseek"] = DeepSeek(provider.profile, http)
                    bridge = DesktopBridge(gate, desktop, Permit(gate.grant.id, thread, ("web",)),
                                           guard=lambda: True, projector=view)
                    async with Host(gate, self.native, desktop_bridge=bridge) as host:
                        outcome = await host.step(thread)
                    if http.failure:
                        raise http.failure
                    self.assertEqual((outcome.finish, outcome.code, outcome.errors), ("local_final", 0, []))
                    self.assertFalse(gate.ledger.pending())
                    self.assertIsNone(bridge.fault)
            finally:
                disable_protocol()
                server.close()
                await server.wait_closed()

            expected = int(scenario in ("stable", "relabel"))
            self.assertEqual((progress["outcome"], progress["http_effects"]),
                             ("atlas" if expected else "hold", ["/record/atlas"] * expected))
            measurements = {}
            with self.open() as runtime:
                for route, count in dict(atlas=expected, birch=0).items():
                    ref = runtime.probe(audit.name, route, refs=(outcome.run,))
                    signed = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
                    self.assertEqual((signed["producer"], signed["causal_refs"], signed["payload"]["covered"],
                                      signed["payload"]["detail"]["value"]), ("observer", [outcome.run], True, count))
                    measurements[route] = dict(ref=ref, count=count)
            actions = {row.data["call"]: row for row in journal.items("action").values()
                       if row.data.get("capability") == KIND}
            self.assertEqual(set(actions), {tool["call"] for tool in progress["tools"]})
            for tool in progress["tools"]:
                action = actions[tool["call"]]
                self.assertEqual((action.data["state"], action.data["attempts"]),
                                 ("finished" if tool["rc"] == 0 else "failed", 1))
                tool["action_ref"] = action.ref
            journal.refresh()
            cold = replay(self.control)
            self.assertEqual(cold.checksum(), journal.checksum())
            progress.update(cold_replay=True, readbacks=measurements, native_run=outcome.run, wire_calls=len(http.calls))

        self.drive(run, profile=profile(calls=14), calls=14, options={"workspace": True})
        if output := os.environ.get("PISCES_AE_E_BROWSER_DRIFT"):
            with Path(output).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(progress, sort_keys=True) + "\n")

    def test_stable(self):
        self.exercise("stable")

    def test_relabel(self):
        self.exercise("relabel")

    def test_removed(self):
        self.exercise("removed")

    def test_ambiguous(self):
        self.exercise("ambiguous")
