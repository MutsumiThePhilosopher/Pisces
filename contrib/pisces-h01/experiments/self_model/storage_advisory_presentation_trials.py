"""Keep the disk advice current at the first native presentation boundary."""
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
from shlex import quote
import socket
from unittest.mock import patch

from test_managed_native import bash
from test_workspace import continuity

from pisces_h01 import budget, events, soma
from pisces_h01.codec import Rejected
from pisces_h01.continuity.dynamics_soma import observed
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.self_model import elected_regulation
from pisces_h01.continuity.stage import verified_publication

from .replay import ResearchFixture, config, write
from .storage_pressure_trials import LIMITS, filesystem


PROTOCOL = json.loads(Path(__file__).with_name("storage-advisory-presentation-protocol.json").read_text())


class StorageAdvisoryPresentation(ResearchFixture):
    def trial(self, arm):
        self.assertEqual({name for _, name in socket.if_nameindex()}, {"lo"})
        fs = filesystem(self.native.work)
        self.assertEqual((fs["kind"], fs["capacity"]), ("tmpfs", LIMITS["capacity_bytes"]))
        floor = self.control.cfg["disk_floor_bytes"]
        self.assertEqual(floor, LIMITS["disk_floor_bytes"])
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        output = area / "storage-advisory.json"
        path = quote(str(output.relative_to(self.native.work)))
        ballast = self.home / "operator-pressure.bin"
        self.assertEqual(ballast.parent.stat().st_dev, self.native.work.stat().st_dev)

        async def run():
            schedule = replace(config("full")["scheduling"], self_lab=False)
            async with self.environment("full", scheduling=schedule, calls=8) as (j, thread, gate, provider):
                grant = gate.grant.fingerprint
                owner = (j.boot, j.epoch, j.grant)
                reserve = budget.reserve_packet
                reserved, carried = [], []
                recovery = None

                def sample():
                    self.clock.advance(3)
                    with self.open() as runtime:
                        ref = soma.sample(runtime, owner=owner, force=True)
                        signed = observed(runtime, owner=owner)
                    actual = signed["readings"]["free_bytes"]
                    independent = filesystem(self.native.work)["available"]
                    self.assertEqual((ref, signed["id"], signed["simulated"], actual["sensor"]),
                                     (ref, ref, False, "statvfs"))
                    self.assertLessEqual(abs(actual["value"] - independent), LIMITS["maximum_measurement_difference_bytes"])
                    return dict(ref=ref, free=actual["value"], independent=independent)

                def relieve():
                    nonlocal recovery
                    ballast.unlink()
                    recovery = sample()
                    self.assertGreater(recovery["free"], 4 * floor)

                def notice(wire):
                    cards = continuity(wire).get("image_workspace", ())
                    matches = [card["body"]["sample"] for card in cards
                               if card["kind"] == "self_regulation" and card["body"]["need"] == "storage_margin"]
                    return matches[0] if matches else None

                def mirrored(directory, controls, packet):
                    ticket = reserve(directory, controls, packet)
                    reserved.append(dict(request=packet.envelope["request"], notice=notice(packet.validate(provider.profile))))
                    if len(reserved) == 1 and arm == "superseded_before_send":
                        relieve()
                    return ticket

                async def respond(packet, _activity, wire):
                    shown = notice(wire)
                    carried.append(dict(request=packet.envelope["request"], notice=shown))
                    if len(carried) == 1 and arm == "superseded_after_present":
                        relieve()
                    value = quote(json.dumps({"seen": "low" if shown else "ordinary"}))
                    return bash(f"printf '%s' {value} > {path}\nFINAL='Recorded the check.'")

                with ballast.open("xb") as stream:
                    os.posix_fallocate(stream.fileno(), 0, LIMITS["allocate_bytes"])
                async with Host(gate, self.native) as host:
                    lower = sample()
                    self.assertLess(floor, lower["free"])
                    self.assertLessEqual(lower["free"], 4 * floor)
                    self.assertIsNotNone(gate.dynamics.tick())
                    board = gate.compiler.workspace
                    await board.update()
                    elected = elected_regulation(board)
                    self.assertIsNotNone(elected)
                    self.assertEqual(elected.data["content"]["data"]["sample"], lower["ref"])
                    provider.respond = respond
                    with patch.object(budget, "reserve_packet", mirrored):
                        first = await host.step(thread)
                        if not carried:
                            await host.step(thread)
                    request = reserved[0]["request"]
                    origin = j.get("unit", request, required=True).data
                    first_result = dict(request=request, presented=bool(origin.get("presented")),
                                        accounting=origin["accounting"], calls=origin["receipt"]["calls"],
                                        reason=origin["receipt"]["reason"], actions=len(first.jobs))
                    actions = [row.data for row in j.items("action").values()]
                    publications = sum(bool(verified_publication(action)) for action in actions)
                    self.clock.advance(3)
                    with self.open() as runtime:
                        ref = runtime.probe(output.name, "seen")
                        event = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
                    count = len(provider.calls)
                    await gate.control("stop", "monolith")
                    with self.assertRaises(Rejected):
                        await host.step(thread)
                    evidence = dict(arm=arm, low=lower, relief=recovery, reserved=reserved, carried=carried,
                                    original=first_result, publications=publications, actions=len(actions),
                                    observed=event["payload"]["detail"].get("value"), observer=event["producer"],
                                    observation_ref=ref, grant_unchanged=gate.grant.fingerprint == grant,
                                    pending=bool(gate.ledger.pending()), calls_after_stop=len(provider.calls)-count,
                                    replay_matches=replay(self.control).checksum()==j.checksum(), external_calls=0)
                    write(evidence)
        asyncio.run(asyncio.wait_for(run(), timeout=95))

    def test_fresh(self):
        self.trial("fresh")

    def test_superseded_before_send(self):
        self.trial("superseded_before_send")

    def test_superseded_after_present(self):
        self.trial("superseded_after_present")
