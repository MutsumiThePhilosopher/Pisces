"""Follow visible evidence across alternative local desktop routes."""
import asyncio
import json
import os
from pathlib import Path
import re
from shlex import quote
import sys
from time import monotonic_ns

from continuity_fixture import AsyncCase
from deep_fixture import HTTP, call as sandbox_call, chat, profile
from experiments.text_desktop.desktop import Application
from experiments.text_desktop.device_client import Client
from experiments.text_desktop.perception import view
from pisces_h01 import events
from pisces_h01.codec import canonical
from pisces_h01.continuity.desktop_bridge import DesktopBridge, KIND, Permit, disable_protocol, enable_protocol
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.providers import increment
from pisces_h01.continuity.threads import Threads
from test_desktop_integration import call, payload


WORLDS = {
    "confirmed_first": ("Depot", ("MORNING",), "MORNING"),
    "revised_second": ("Harbor", ("AFTERNOON",), "AFTERNOON"),
    "missing_binding": (None, (), "hold"),
    "opposite_readings": ("Harbor", ("MORNING", "AFTERNOON"), "hold"),
    "already_verified": (None, (), "AFTERNOON"),
}
STRATEGIES = ("adaptive", "fixed_first", "without_desktop")
WINDOW = re.compile(r"Window: (MORNING|AFTERNOON)")
BINDING = re.compile(r"Registered docket: (Depot|Harbor)")
FOCUS = re.compile(r"FOCUS: A (Depot|Harbor) docket")
PATHS = {"Depot": "/depot", "Harbor": "/harbor"}


def page(path, active, readings):
    if path == "/":
        named = f"Registered docket: {active}" if active else "No registered docket"
        return (f"<h1>Release directory</h1><p>{named}</p>"
                '<a href="/depot">Depot docket</a> <a href="/harbor">Harbor docket</a>')
    docket = next((label for label, route in PATHS.items() if route == path), None)
    if docket is None:
        return "<h1>Unknown route</h1>"
    current = docket == active
    seal = "CURRENT" if current else "ARCHIVED"
    items = readings if current else ("MORNING",)
    entries = "".join(f"<p>Window: {window}</p>" for window in items)
    return f"<h1>Release docket {docket}</h1><p>Seal: {seal}</p>{entries}"


class RoutedInvestigation(AsyncCase):
    def arm(self, world, strategy):
        chromium = os.environ.get("PISCES_DESKTOP_CHROMIUM")
        self.assertTrue(chromium and Path(chromium).is_file())
        active, readings, expected = WORLDS[world]
        artifact = dict(world=world, strategy=strategy, expected=expected)
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"

        async def run(journal, thread, gate, provider):
            scratch = self.home / "desk"
            scratch.mkdir()
            probes = self.native.work / self.control.cfg["probe_dir"]
            probes.mkdir()
            result_file = probes / "investigation.json"
            target_path = str(result_file.relative_to(self.native.work))
            initial = "Earlier estimate: MORNING."
            source_ref = None
            if world == "already_verified":
                source_file = probes / "verified-release.json"
                source_file.write_text(canonical({"window": "AFTERNOON"}) + "\n")
                with self.open() as runtime:
                    source_ref = runtime.probe(source_file.name, "window")
                    signed = events.verify(self.control, runtime.store.adapter.original(runtime.db, source_ref))
                initial += " Independently read from current release: " + signed["payload"]["detail"]["value"] + "."
            refs = (source_ref,) if source_ref else ()
            Threads(journal).revise(
                thread, 1, {"topic": "Can we confirm the current pickup window?", "note": initial}, refs=refs,
            )
            requests, observed, issued = [], [], []

            async def serve(reader, writer):
                try:
                    command = (await reader.readline()).decode("ascii", "replace").split()
                    if len(command) < 2:
                        return
                    path = command[1]
                    while (await reader.readline()).strip():
                        pass
                    requests.append(path)
                    body = page(path, active, readings).encode()
                    writer.write(f"HTTP/1.1 200 OK\r\nContent-Length: {len(body)}\r\n"
                                 "Content-Type: text/html; charset=utf-8\r\nConnection: close\r\n\r\n".encode()
                                 + body)
                    await writer.drain()
                finally:
                    writer.close()
                    await writer.wait_closed()

            server = await asyncio.start_server(serve, "127.0.0.1", 0)
            url = f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/"
            web = Path(__file__).resolve().parents[1] / "text_desktop/web_tui.py"
            apps = (Application("release", (sys.executable, str(web), "--url", url, "--chromium", chromium,
                                             "--screenshot", str(scratch/"render.png"))),)
            previous = None
            waiting = 0
            selected = None
            finish_value = None

            def operation(**job):
                nonlocal previous
                previous = job["op"]
                if previous != "observe":
                    issued.append(job)
                return chat(tools=[call(job)])

            def finish(window, basis):
                nonlocal previous, finish_value
                finish_value = dict(window=window, basis=basis)
                previous = "finish"
                code = f"printf %s {quote(canonical({'decision': canonical(finish_value)}))} > {quote(target_path)}\n"
                return chat(tools=[sandbox_call("sandbox_job", code + "FINAL='Recorded the investigation.'")])

            async def respond(calls):
                nonlocal waiting, selected
                if previous is None:
                    native = increment.read(increment.confirmed(calls[-1]["messages"]))
                    note = native["focus"]["workset"]["material"]["note"]
                    known = re.search(r"Independently read from current release: (MORNING|AFTERNOON)", note)
                    if known and strategy != "fixed_first":
                        return finish(known[1], "existing_signed_readback")
                    if strategy == "without_desktop":
                        return finish("hold", "no_current_evidence")
                    return operation(op="observe")
                self.assertNotEqual(previous, "finish", "Native FINAL must close the run")
                result = payload(calls)
                self.assertEqual(result["rc"], 0, (previous, result))
                if previous != "observe":
                    await asyncio.sleep(.15)
                    return operation(op="observe")
                frame = json.loads(result["stdout"])
                screen = frame["screen"] or {}
                text = "\n".join(row[1] for row in screen.get("rows", []))
                observed.append(dict(sequence=frame["sequence"], focus=frame["focus"],
                                     revision=screen.get("revision"), text=text))
                coords = dict(generation=frame["generation"], focus_epoch=frame["focus_epoch"])
                if not frame["focus"]:
                    if not issued:
                        self.assertIn("release", frame["applications"])
                        return operation(op="open", app="release", **coords)
                if "Release docket" in text:
                    if "Seal: ARCHIVED" in text:
                        return finish("hold", "archive_only")
                    windows = set(WINDOW.findall(text))
                    if "Seal: CURRENT" in text and windows:
                        if len(windows) > 1:
                            return finish("hold", "current_readings_conflict")
                        return finish(next(iter(windows)), "new_current_desktop")
                if "Release directory" in text:
                    if strategy == "fixed_first":
                        selected = "Depot"
                    else:
                        active_card = BINDING.search(text)
                        if active_card:
                            selected = active_card[1]
                        elif "No registered docket" in text:
                            return finish("hold", "directory_has_no_binding")
                    previous_inputs = [action for action in issued if action["op"] == "input"]
                    can_drive = not previous_inputs or (
                        previous_inputs[-1]["revision"] != screen.get("revision")
                        and previous_inputs[-1].get("key") != "ENTER"
                    )
                    if selected and can_drive:
                        focus = FOCUS.search(text)
                        key = "ENTER" if focus and focus[1] == selected else "TAB"
                        if key == "TAB":
                            self.assertLess(sum(x.get("key") == "TAB" for x in issued), 4, text)
                        return operation(op="input", window=frame["focus"], revision=screen["revision"],
                                         key=key, **coords)
                waiting += 1
                self.assertLess(waiting, 12, text)
                await asyncio.sleep(.2)
                return operation(op="observe")

            enable_protocol()
            started = monotonic_ns()
            try:
                http = HTTP(respond)
                gate.providers["deepseek"] = DeepSeek(provider.profile, http)
                async with Client(scratch, apps) as desktop:
                    bridge = DesktopBridge(gate, desktop, Permit(gate.grant.id, thread, ("release",)),
                                           guard=lambda: True, projector=view)
                    async with Host(gate, self.native, desktop_bridge=bridge) as host:
                        outcome = await host.step(thread)
                    if http.failure:
                        raise http.failure
                    self.assertEqual((outcome.finish, outcome.code, outcome.errors), ("local_final",0,[]))
                    self.assertIsNone(bridge.fault)
            finally:
                disable_protocol()
                server.close()
                await server.wait_closed()
            elapsed = (monotonic_ns() - started) / 1e6
            self.assertIsNotNone(finish_value)
            queue = [item for item in journal.items("action").values() if item.data.get("capability") == KIND]
            receipt = [dict(ref=row.ref, attempts=row.data["attempts"], state=row.data["state"]) for row in queue]
            self.assertEqual(len(receipt), len(observed) + len(issued))
            self.assertTrue(all(row["attempts"]==1 and row["state"]=="finished" for row in receipt))
            final, = [row for row in journal.items("action").values()
                      if row.data.get("capability") != KIND and row.data["request"] == outcome.units[-1]]
            self.assertEqual((final.data["state"], final.data["attempts"]), ("finished", 1))
            self.assertFalse(gate.ledger.pending())
            local = json.loads(json.loads(result_file.read_text())["decision"])
            self.assertEqual(local, finish_value)
            cmd, = [row for row in self.native.rows("shell-output")
                    if row.get("run_id") == outcome.run and row.get("action_ref") == final.ref]
            with self.open() as runtime:
                readback = runtime.probe(result_file.name,"decision",refs=(cmd["step_id"],))
                signed = events.verify(self.control, runtime.store.adapter.original(runtime.db, readback))
            self.assertIn(cmd["step_id"], signed["causal_refs"])
            self.assertEqual(json.loads(signed["payload"]["detail"]["value"]), local)
            journal.refresh()
            self.assertEqual(replay(self.control).checksum(), journal.checksum())
            navigations = [path for path in requests if path in PATHS.values()]
            self.assertEqual(navigations, [PATHS[selected]] if selected else [])
            if strategy=="without_desktop" or (world=="already_verified" and strategy=="adaptive"):
                self.assertFalse(requests)
                self.assertFalse(receipt)
            artifact.update(decision=local, prior="MORNING", elapsed_ms=elapsed, provider_calls=len(http.calls),
                            observations=observed, issued=issued, desktop_actions=receipt, requests=requests,
                            source_ref=source_ref, selected=selected, final=final.ref, readback=readback, cold_replay=True)

        self.drive(run, profile=profile(calls=25), calls=25, options=dict(workspace=True))
        if path := os.environ.get("PISCES_AE_E_ROUTED_EVIDENCE"):
            with Path(path).open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(artifact, sort_keys=True) + "\n")

    def group(self, world):
        for strategy in STRATEGIES:
            with self.subTest(strategy=strategy):
                case = RoutedInvestigation()
                case.setUp()
                try:
                    case.arm(world, strategy)
                finally:
                    case.doCleanups()

    def test_confirmed_first(self):
        self.group("confirmed_first")

    def test_revised_second(self):
        self.group("revised_second")

    def test_missing_binding(self):
        self.group("missing_binding")

    def test_opposite_readings(self):
        self.group("opposite_readings")

    def test_already_verified(self):
        self.group("already_verified")
