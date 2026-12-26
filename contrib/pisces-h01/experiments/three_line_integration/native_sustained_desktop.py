"""Run concurrent desktop perception and competing Inbox work through the owner."""
import asyncio
from contextlib import AsyncExitStack
import json
import os
from pathlib import Path
from shlex import quote
import sys

from continuity_fixture import AsyncCase, Provider, message
from deep_fixture import HTTP, call as tool, chat, profile
from test_desktop_integration import call, payload
from test_workspace import continuity

from experiments.cd.native_ae_e import APP, MARKER, until
from experiments.text_desktop.desktop import Application
from experiments.text_desktop.device_client import Client
from experiments.text_desktop.perception import view
from pisces_h01 import budget, events
from pisces_h01.codec import canonical
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.desktop_bridge import DesktopBridge, KIND, Permit, disable_protocol, enable_protocol
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.stage import verified_publication
from pisces_h01.continuity.threads import Threads


def presented_body(gate, provider, calls):
    packet = gate.active.packet
    native = continuity(packet.validate(provider.profile))
    assert "h02_state" in native, ("missing presented H02", packet.manifest["omitted"])
    frame = native["h02_state"]
    assert frame["source"] in canonical(calls[-1]["messages"])
    assert "self_snapshot" in frame, ("missing presented capability view", frame["source"])
    body = frame["self_snapshot"]
    return dict(claim=body["instruments"]["desktop"], scope=frame["scope"], authority=body["authority"])


class SustainedDesktop(AsyncCase):
    body_recovery = False
    reelection = False
    scoped = False
    accepted_reelection = False

    def exercise(self, revoke):
        evidence = {"revoke": revoke}

        async def run():
            folder = self.home / "continuous-desktop"
            folder.mkdir()
            signals = {name: folder / f"{name}.signal" for name in ("target", "other")}
            receipts = {name: folder / f"{name}.received" for name in signals}
            apps = [Application(name, (sys.executable, "-u", "-c", APP, str(signals[name]), str(receipts[name])))
                    for name in signals]
            rounds = 4 if self.reelection else 3
            cfg = dict(profile=profile(calls=12), calls=12, rounds=rounds, duration=600_000,
                       options={"workspace": True}, rest_ms=0,
                       scheduling=Scheduling(exploration=False, listen_when_idle=True,
                                             image_cognition=self.body_recovery, image_recall=not self.body_recovery,
                                             h02_dynamics=self.body_recovery, self_model=self.body_recovery,
                                             common_projection=self.scoped))
            if self.body_recovery:
                cfg["options"].update(common_attention=True, multi_reflections=True)
                cfg["extra"] = (Provider(Backend("codex", "gpt-offline-terra", "codex_ephemeral", 1,
                                                  ("synthetic",), max_output=1024)),)
            async with AsyncExitStack() as devices:
                device = await devices.enter_async_context(Client(folder, apps))
                async def screen_ready():
                    state = await asyncio.to_thread(device.observe)
                    return "Fixture ready" in str(state["screen"]["rows"])

                other = await asyncio.to_thread(device.open, "other")
                await until(screen_ready)
                target = await asyncio.to_thread(device.open, "target")
                await until(screen_ready)

                async with self.env(**cfg) as (journal, thread, gate, provider):
                    threads = Threads(journal)
                    epoch = journal.epoch
                    candidates = [threads.open(topic, delta={"note": topic} if self.body_recovery else None)
                                  for topic in ("Read the gauge", "Review a note")]
                    for candidate in candidates:
                        threads.transition(candidate, 1, "dormant", "awaiting_input")
                    held, release = asyncio.Event(), asyncio.Event()
                    device_permitted = True
                    observed = {}
                    tool_result = {}
                    old_body = {}
                    local_claims = {}
                    local = {}
                    handoff = {}
                    if self.reelection:
                        evidence["board_reelection"] = handoff
                        evidence["projection"] = "scoped" if self.scoped else "full"
                    if self.body_recovery:
                        area = self.native.work / self.control.cfg["probe_dir"]
                        area.mkdir()
                        local = {tid: area / f"survivor-{index}.json" for index, tid in enumerate(candidates)}

                    def input_from(state):
                        return chat(tools=[call(dict(op="input", text=MARKER, window=state["focus"],
                                                     generation=state["generation"],
                                                     focus_epoch=state["focus_epoch"],
                                                     revision=state["screen"]["revision"]))])

                    async def respond(calls):
                        turn = len(calls)
                        if self.body_recovery:
                            active = gate.active.e
                            if active["role"] != "monolith":
                                return chat("The synthetic check is documented.")
                            tid = active["thread"]
                            if self.reelection and tid == thread and "stale_service" in handoff:
                                if "retry_request" not in handoff:
                                    current = presented_body(gate, provider, calls)
                                    handoff.update(retry_request=active["request"], retry_claim=current["claim"])
                                    if not current["claim"]["available"]:
                                        return chat("The desktop is unavailable under this grant.")
                                    self.assertEqual(current["claim"]["generation"], observed["generation"])
                                    handoff["retry_input"] = active["request"]
                                    return input_from(observed)
                                return chat("The new request used the unchanged target observation.")
                            if tid in local and tid not in local_claims:
                                current = presented_body(gate, provider, calls)
                                local_claims[tid] = current["claim"]
                                if current["claim"]["available"]:
                                    return chat("Desktop remains the selected instrument.")
                                target_file = quote(str(local[tid].relative_to(self.native.work)))
                                expected = quote(canonical({"status": local[tid].stem}))
                                return chat(tools=[tool("sandbox_job", f"printf '%s' {expected} > {target_file}")])
                        if turn == 1:
                            if self.body_recovery:
                                old_body.update(presented_body(gate, provider, calls))
                            return chat(tools=[call({"op": "observe"})])
                        if turn == 2:
                            observed.update(json.loads(payload(calls)["stdout"]))
                            self.assertEqual(observed["focus"], target)
                            if self.reelection:
                                packet = gate.active.packet
                                parts = packet.manifest["included"]
                                cards = [card["id"] for part in parts if part["kind"] == "image_workspace"
                                         for card in part["native_cards"]]
                                board = journal.get("cursor", "board", required=True)
                                self.assertTrue(cards)
                                handoff.update(original_request=gate.active.e["request"], original_cards=cards,
                                               original_head=board.ref, original_selected=board.data["selected"])
                            if not self.accepted_reelection:
                                held.set()
                                await asyncio.wait_for(release.wait(), 20)
                            if self.body_recovery:
                                evidence["input_proposed"] = True
                            return input_from(observed)
                        if turn == 3 and not self.body_recovery:
                            tool_result.update(payload(calls))
                        return chat("The fixture returned an observation.")

                    wire = HTTP(respond)
                    gate.providers["deepseek"] = DeepSeek(provider.profile, wire)
                    bridge = DesktopBridge(gate, device, Permit(gate.grant.id, thread, tuple(signals)),
                                           guard=lambda: device_permitted, projector=view)

                    async def receive():
                        nonlocal device_permitted
                        await asyncio.wait_for(held.wait(), 25)
                        try:
                            signals["other"].touch()

                            async def repaint():
                                for row in journal.items("inbox").values():
                                    sample = row.data["observation"]
                                    if sample["source"] != "desktop.sensor":
                                        continue
                                    event = json.loads(sample["content"])
                                    if (event.get("window") == other and event["kind"] == "screen"
                                            and event["sequence"] > observed["sequence"]):
                                        return row.ref

                            evidence["desktop_during_model"] = await until(repaint)
                            self.assertEqual(len(wire.calls), 2)
                            stimuli = [message(candidate, index, f"Independent reading {index}")
                                       for index, candidate in enumerate(candidates)]
                            await asyncio.gather(*(gate.inbox.receive(row) for row in stimuli))

                            async def both_ready():
                                return all(threads.get(candidate)[0].data["state"] == "runnable"
                                           for candidate in candidates)

                            await until(both_ready)
                            evidence["competing_inputs"] = [journal.get("inbox", row.id).ref for row in stimuli]
                            if revoke:
                                device_permitted = False
                                self.assertFalse(bridge.allowed())
                            if self.body_recovery and not self.accepted_reelection:
                                self.assertIsNotNone(await asyncio.to_thread(gate.dynamics.tick))
                            if self.reelection:
                                await gate.compiler.workspace.update()
                                board = journal.get("cursor", "board", required=True)
                                self.assertNotEqual(board.ref, handoff["original_head"])
                                selected = board.data["selected"]
                                self.assertTrue(set(handoff["original_cards"]).difference(selected))
                                handoff.update(next_head=board.ref, next_selected=selected)
                            self.assertFalse(any(path.exists() for path in receipts.values()))
                        finally:
                            release.set()

                    async def archive(stretch, _ended):
                        if self.reelection and stretch.thread == thread and "stale_service" not in handoff:
                            if wire.failure:
                                raise wire.failure
                            self.assertEqual(stretch.finish, "stale")
                            service = journal.get("service", stretch.id, required=True)
                            self.assertEqual(journal.events[service.ref]["kind"], "focus.yielded")
                            self.assertIn(handoff["original_request"], stretch.units)
                            handoff.update(stale_service=service.ref, stale_finish=stretch.finish)
                            if self.accepted_reelection:
                                path = receipts["target"]
                                handoff["old_input_at_cancel"] = path.read_text() if path.is_file() else ""
                                self.assertEqual(handoff["old_input_at_cancel"], "")
                                self.assertIsNotNone(await asyncio.to_thread(gate.dynamics.tick))
                            return
                        current, _ = threads.get(stretch.thread)
                        threads.transition(stretch.thread, current.version, "archived", "fixture_finished")

                    async with Host(gate, self.native, desktop_bridge=bridge) as host:
                        if self.accepted_reelection:
                            record = host.broker.record

                            async def record_before_election(ident, state, **fields):
                                terminal = await record(ident, state, **fields)
                                row = journal.get("action", ident, required=True)
                                if (state == "running" and fields.get("capability") == KIND
                                        and row.data["request"] == handoff.get("original_request")):
                                    handoff["running"] = dict(ref=row.ref, id=ident, state=state,
                                                              request=row.data["request"])
                                    held.set()
                                    await asyncio.wait_for(release.wait(), 20)
                                return terminal

                            host.broker.record = record_before_election
                        if self.reelection:
                            async def initial_screen():
                                for row in journal.items("inbox").values():
                                    sample = row.data["observation"]
                                    if sample["source"] != "desktop.sensor":
                                        continue
                                    frame = json.loads(sample["content"])
                                    if frame["kind"] == "screen" and frame["window"] == target:
                                        return row.ref

                            evidence["initial_screen"] = await until(initial_screen)
                        if self.body_recovery:
                            self.assertIsNotNone(await asyncio.to_thread(gate.dynamics.tick))
                        if self.reelection:
                            await gate.compiler.workspace.update()
                        status, _ = await asyncio.gather(Cognition(host, displayed=archive).run(), receive())
                    if wire.failure:
                        raise wire.failure
                    if self.body_recovery:
                        evidence["old_diagnostic"] = dict(
                            phase=status["phase"], wire_calls=len(wire.calls),
                            units=[dict(state=row.data["state"], accounting=row.data["accounting"],
                                        reason=(row.data.get("receipt") or {}).get("reason"))
                                   for row in journal.items("unit").values()])
                    self.assertEqual((status["phase"], status["ended"]), ("rounds", rounds), status)
                    self.assertEqual(status["failures"], [])
                    if not self.body_recovery:
                        self.assertEqual(tool_result["rc"], 125 if revoke else 0)
                    decisions = []
                    for ref, event in journal.events.items():
                        if event["kind"] == "focus.arbitration":
                            decisions.append((ref, journal.detail(ref)["facts"]["decision"]))
                    if self.reelection:
                        contest = next((ref, decision) for ref, decision in decisions
                                       if set(candidates) <= set(decision["admitted"]))
                    else:
                        contest, = [(ref, decision) for ref, decision in decisions
                                    if set(decision["admitted"]) == set(candidates)]
                    evidence["contest"] = {"ref": contest[0], **contest[1]}
                    self.assertEqual({decision["winner"] for _, decision in decisions}, {thread, *candidates})
                    desktop_actions = [row for row in journal.items("action").values()
                                       if row.data.get("capability") == KIND]
                    desktop_actions.sort(key=lambda row: journal.events[row.ref]["seq"])
                    if self.accepted_reelection:
                        original, = [row for row in desktop_actions
                                     if row.data["request"] == handoff["original_request"]]
                        self.assertEqual((original.data["state"], original.data["reason"]),
                                         ("cancelled", "action_stale"))
                        handoff["cancelled"] = dict(ref=original.ref, id=original.data["id"],
                                                    request=original.data["request"], state=original.data["state"],
                                                    reason=original.data["reason"],
                                                    prior_ref=journal.events[original.ref]["refs"][0])
                        desktop_actions.remove(original)
                    states = [row.data["state"] for row in desktop_actions]
                    if self.reelection:
                        self.assertEqual(states, ["finished"] * (1 if revoke else 2))
                        handoff["actions"] = [dict(ref=row.ref, request=row.data["request"], rc=row.data["rc"])
                                              for row in desktop_actions]
                        self.assertNotIn(handoff["original_request"], [row["request"] for row in handoff["actions"]])
                    elif self.body_recovery and revoke:
                        self.assertIn(states, [["finished"], ["finished", "failed"]])
                    else:
                        self.assertEqual(states, ["finished", "failed" if revoke else "finished"])
                    self.assertTrue(all(row.data["attempts"] == 1 for row in desktop_actions))
                    if self.body_recovery:
                        self.assertTrue(evidence["input_proposed"])
                        terminals = [row.data["rc"] for row in desktop_actions]
                        if self.reelection:
                            self.assertTrue(all(rc == 0 for rc in terminals))
                        elif len(terminals) == 2:
                            self.assertEqual(terminals, [0, 125 if revoke else 0])
                        else:
                            self.assertEqual(terminals, [0])
                        evidence["desktop_terminal_rcs"] = terminals
                    self.assertFalse(gate.ledger.pending())
                    evidence["desktop_actions"] = [row.ref for row in desktop_actions]
                    if not revoke:
                        async def delivered():
                            return receipts["target"].is_file() and receipts["target"].read_text() == MARKER

                        await until(delivered)
                    actual = receipts["target"].read_text() if receipts["target"].is_file() else ""
                    self.assertEqual(actual, "" if revoke else MARKER)
                    self.assertFalse(receipts["other"].exists())
                    evidence["target_readback"] = actual
                    if self.body_recovery:
                        survivor_effects = []
                        for tid, path in local.items():
                            row, = [row for row in journal.items("action").values() if row.data["thread"] == tid]
                            with self.open() as runtime:
                                ref = runtime.probe(path.name, "status")
                                probe = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
                            survivor_effects.append(dict(thread=tid, claim=local_claims[tid], publication=verified_publication(row.data),
                                                         attempts=row.data["attempts"], expected=path.stem, probe=ref,
                                                         signer=probe["producer"], mode=probe["mode"],
                                                         readback=probe["payload"]["detail"].get("value")))
                        evidence.update(arm="revoked" if revoke else "unchanged",
                                        old=dict(**old_body, root=journal.control.root, grant=journal.grant,
                                                 epoch=journal.epoch, observed_generation=observed["generation"],
                                                 terminals=[row.ref for row in journal.items("action").values()],
                                                 competing_inputs=evidence["competing_inputs"], local=survivor_effects,
                                                 actual_input=actual, replay=replay(self.control).checksum()==journal.checksum()))

                self.assertEqual(replay(self.control).checksum(), journal.checksum())
                self.assertTrue(budget.snapshot(self.control.directory)["paused"])
                if self.body_recovery:
                    evidence["old_budget_paused"] = True
                (self.control.directory / budget.FILENAME).rename(self.control.directory / "initial-budget.sqlite")
                next_device, next_target, next_signal = device, target, signals["target"]
                replacement_input = None
                if self.body_recovery:
                    replacement = self.home / "replacement-desktop"
                    replacement.mkdir()
                    next_signal, replacement_input = replacement / "target.signal", replacement / "target.received"
                    replacement_app = Application("target", (sys.executable, "-u", "-c", APP, str(next_signal),
                                                              str(replacement_input)))
                    next_device = await devices.enter_async_context(Client(replacement, [replacement_app]))
                    next_target = await asyncio.to_thread(next_device.open, "target")

                    async def replacement_ready():
                        state = await asyncio.to_thread(next_device.observe)
                        return "Fixture ready" in str(state["screen"]["rows"])

                    await until(replacement_ready)
                async with self.env(journal=Journal(self.control), **{**cfg, "rounds": 1}) as (
                    restarted, focus, gate, provider
                ):
                    self.assertGreater(restarted.epoch, epoch)
                    before_inbox = restarted.items("inbox")

                    async def fresh_screen():
                        for ident, row in restarted.items("inbox").items():
                            sample = row.data["observation"]
                            if (ident not in before_inbox and sample["source"] == "desktop.sensor"
                                    and sample["threads"] == [focus]):
                                event = json.loads(sample["content"])
                                if event["kind"] == "screen" and event["window"] == next_target:
                                    return row.ref

                    new_body = {}
                    async def read_existing(calls):
                        if len(calls) == 1:
                            if self.body_recovery:
                                new_body.update(presented_body(gate, provider, calls))
                            next_signal.touch()
                            evidence["restart_screen"] = await until(fresh_screen)
                            return chat(tools=[call({"op": "observe"})])
                        return chat("Observed existing desktop.")

                    read_only = HTTP(read_existing)
                    gate.providers["deepseek"] = DeepSeek(provider.profile, read_only)
                    before = restarted.items("action")
                    bridge = DesktopBridge(gate, next_device, Permit(gate.grant.id, focus, ("target",) if self.body_recovery else tuple(signals)),
                                           guard=lambda: True, projector=view)
                    async with Host(gate, self.native, desktop_bridge=bridge) as host:
                        if self.body_recovery:
                            self.assertIsNotNone(await asyncio.to_thread(gate.dynamics.tick))
                        status = await Cognition(host).run()
                    if read_only.failure:
                        raise read_only.failure
                    self.assertEqual((status["phase"], status["ended"]), ("rounds", 1))
                    latest = restarted.items("action")
                    self.assertTrue(all(latest[key] == value for key, value in before.items()))
                    new_action, = [row for key, row in latest.items() if key not in before]
                    self.assertEqual((new_action.data["state"], new_action.data["capability"]), ("finished", KIND))
                    self.assertEqual(receipts["target"].read_text() if receipts["target"].is_file() else "", actual)
                    evidence["restart"] = {"epoch": restarted.epoch, "observe": new_action.ref}
                    if self.body_recovery:
                        actual_replacement = await asyncio.to_thread(next_device.observe)
                        self.assertEqual(new_action.data["rc"], 0)
                        terminal = restarted.events[new_action.ref]
                        evidence.update(
                            new=dict(**new_body, root=restarted.control.root, grant=restarted.grant, epoch=restarted.epoch,
                                     screen_ref=evidence["restart_screen"], observed_generation=actual_replacement["generation"],
                                     receipt=new_action.ref, receipt_grant=terminal["grant"], receipt_epoch=terminal["epoch"],
                                     old_actions_preserved=all(latest[key]==value for key,value in before.items()),
                                     old_input_after_observe=receipts["target"].read_text() if receipts["target"].is_file() else "",
                                     replacement_input=replacement_input.read_text() if replacement_input.is_file() else "",
                                     old_screen_preserved=device.observe()["generation"]==observed["generation"]),
                            external_model_calls=sum(len(service.calls) for service in (wire, read_only) if service.external),
                            pending=bool(gate.ledger.pending()))
                self.assertEqual(replay(self.control).checksum(), restarted.checksum())
                if self.body_recovery:
                    evidence["new"]["replay"] = True

        enable_protocol()
        try:
            asyncio.run(asyncio.wait_for(run(), 100))
            evidence["passed"] = True
        finally:
            disable_protocol()
            key = "PISCES_DESKTOP_OWNER_RECOVERY_TRACE" if self.body_recovery else "PISCES_SUSTAINED_DESKTOP_TRACE"
            if path := os.environ.get(key):
                with Path(path).open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(evidence, sort_keys=True) + "\n")

    def test_background_repaint_competing_input_effect_and_restart(self):
        self.exercise(False)

    def test_desktop_revocation_blocks_effect_and_preserves_other_work(self):
        self.exercise(True)


class DesktopOwnerRecovery(SustainedDesktop):
    body_recovery = True


class DesktopReelection(DesktopOwnerRecovery):
    reelection = True


class ScopedDesktopReelection(DesktopReelection):
    scoped = True


class AcceptedDesktopReelection(ScopedDesktopReelection):
    accepted_reelection = True
