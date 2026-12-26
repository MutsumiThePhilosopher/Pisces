"""Probe signed resource age and cooldown with real tmpfs and separate clocks."""
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
from shlex import quote
import socket
import time
from unittest.mock import patch

from test_managed_native import bash
from test_workspace import continuity

from pisces_h01 import events, soma
from pisces_h01.codec import Rejected
from pisces_h01.continuity.dynamics_soma import observed
from pisces_h01.continuity.journal import parents, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.self_model import elected_regulation, nominations
from pisces_h01.continuity.stage import verified_publication

from .replay import ResearchFixture, config, write
from .storage_pressure_trials import LIMITS, filesystem


PROTOCOL = json.loads(Path(__file__).with_name("soma-elapsed-protocol.json").read_text())


class SomaElapsedTrials(ResearchFixture):
    def test_steady(self):
        self.run_arm("steady")

    def test_expired(self):
        self.run_arm("expired")

    def test_resample(self):
        self.run_arm("resample")

    def run_arm(self, arm):
        self.assertEqual({name for _, name in socket.if_nameindex()}, {"lo"})
        asyncio.run(asyncio.wait_for(self.trial(arm), timeout=75))

    async def trial(self, arm):
        settings = PROTOCOL["arms"][arm]
        schedule = replace(config("full")["scheduling"], self_lab=False, fresh_ms=PROTOCOL["board_fresh_ms"])
        fixture = self.home / "disk-pressure.bin"
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        output = area / "elapsed-advice.json"
        path = quote(str(output.relative_to(self.native.work)))
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"
        elapsed = 0
        carried = []

        with fixture.open("xb") as stream:
            os.posix_fallocate(stream.fileno(), 0, LIMITS["allocate_bytes"])
        # The child sampler uses the host clock. Keep the initial observation on
        # that same origin before advancing elapsed time in the test supervisor.
        monotonic_origin = time.monotonic_ns() // 1_000_000
        with patch.object(soma, "monotonic_ms", lambda: monotonic_origin + elapsed, create=True):
            async with self.environment("full", monotonic=lambda: elapsed / 1000, calls=8,
                                        scheduling=schedule) as (j, thread, gate, provider):
                owner = (j.boot, j.epoch, j.grant)
                board = gate.compiler.workspace
                grant = gate.grant.fingerprint

                def sample(*, force):
                    with self.open() as runtime:
                        ref = soma.sample(runtime, owner=owner, force=force)
                        stored = soma.latest(runtime.db)
                        accepted = observed(runtime, owner=owner)
                    return dict(ref=ref, wall=stored["ts"], view=accepted["id"] if accepted else None,
                                sensor=stored["readings"]["free_bytes"]["sensor"],
                                stored=stored["readings"]["free_bytes"]["value"],
                                independent=filesystem(self.native.work)["available"])

                async def respond(_packet, _activity, wire):
                    cards = continuity(wire).get("image_workspace", ())
                    advice = [card["body"]["sample"] for card in cards if card["kind"] == "self_regulation"
                              and card["body"]["need"] == "storage_margin"]
                    carried.append(advice)
                    value = quote(json.dumps({"seen": "low" if advice else "ordinary"}))
                    return bash(f"printf '%s' {value} > {path}\nFINAL='Observed resource advice.'")

                async with Host(gate, self.native) as host:
                    first = sample(force=True)
                    gate.dynamics.tick()
                    await board.update()
                    original = elected_regulation(board)
                    self.assertIsNotNone(original)
                    original_id = next(ident for ident, row in j.items("workspace").items() if row.ref == original.ref)
                    old_cursor = j.get("cursor", gate.dynamics.id, required=True)
                    board_cursor = j.get("cursor", "board", required=True)
                    elapsed = settings["elapsed_ms"]
                    self.clock.advance(PROTOCOL["wall_advance_ms"])
                    if settings["release"]:
                        fixture.unlink()
                    with self.open() as runtime:
                        recent = observed(runtime, owner=owner)
                    instant = dict(wall=self.clock(), elapsed=int((j.monotonic() - j.zero) * 1000),
                                   h02=j.get("cursor", gate.dynamics.id).ref,
                                   h03=j.get("cursor", "board").ref,
                                   view=recent["id"] if recent else None,
                                   alive=board.alive(original, original_id),
                                   elected=bool(elected_regulation(board)),
                                   nominations=len(nominations(board, self.clock())),
                                   actual=filesystem(self.native.work))
                    updated = sample(force=False) if settings["resample"] else None
                    if updated:
                        gate.dynamics.tick()
                        await board.update()
                    after = j.get("cursor", gate.dynamics.id, required=True).data["self_model"]["sample"]
                    provider.respond = respond
                    await host.step(thread)
                    with self.open() as runtime:
                        effect = runtime.probe(output.name, "seen")
                        event = events.verify(self.control, runtime.store.adapter.original(runtime.db, effect))
                    await gate.control("stop", "monolith")
                    with self.assertRaises(Rejected):
                        await host.step(thread)
                    actions = [item.data for item in j.items("action").values()]
                    write(dict(arm=arm, first=first, instant=instant, sample_after=updated, after=after,
                               initial_h02=old_cursor.ref, initial_h03=board_cursor.ref,
                               initial_parents=parents(j.events[old_cursor.ref], j.detail(old_cursor.ref)),
                               board_until=original.data["until"], board_elapsed_until=original.data["expiry"],
                               interval_ms=self.control.cfg["sample_interval_seconds"] * 1000,
                               floor=self.control.cfg["disk_floor_bytes"], carried=carried,
                               independent={"source": event["producer"], "ref": effect,
                                            "value": event["payload"]["detail"].get("value")},
                               calls=len(provider.calls), actions=len(actions),
                               published=sum(bool(verified_publication(action)) for action in actions),
                               permits=gate.ledger.report()["used"], pending=bool(gate.ledger.pending()),
                               stopped=bool(gate.controls.status("monolith")),
                               grant=grant == gate.grant.fingerprint, external_calls=int(provider.external),
                               replay=replay(self.control).checksum() == j.checksum()))
