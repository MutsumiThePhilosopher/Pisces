"""Read the actual native wire, action and observer evidence across Host attachment."""
import asyncio
from dataclasses import replace
import json
from pathlib import Path
from shlex import quote

from test_managed_native import bash
from test_workspace import continuity

from pisces_h01 import events
from pisces_h01.codec import Rejected
from pisces_h01.continuity.dynamics_view import present
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.stage import verified_publication
from pisces_h01.continuity.threads import Threads

from .replay import ResearchFixture, config, write

PLAN = json.loads(Path(__file__).with_name("shell-view-protocol.json").read_text())


def available(view):
    snapshot = (view or {}).get("self_snapshot")
    return snapshot["instruments"]["local_shell"]["available"] if snapshot else "absent"


class ShellViewTrials(ResearchFixture):
    def test_attach_after_sample(self):
        self.run_arm("attach_after_sample")

    def test_attach_before_sample(self):
        self.run_arm("attach_before_sample")

    def test_no_interoception(self):
        self.run_arm("no_interoception")

    def run_arm(self, arm):
        asyncio.run(asyncio.wait_for(self.trial(arm), timeout=60))

    async def trial(self, arm):
        mode = "no_interoception" if arm == "no_interoception" else "no_broadcast"
        scheduling = replace(config(mode)["scheduling"], self_lab=False)
        folder = self.native.work / self.control.cfg["probe_dir"]
        folder.mkdir()
        output = folder / "shell-view.json"
        destination = quote(str(output.relative_to(self.native.work)))
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"
        sent = []

        async def respond(packet, _activity, wire):
            view = continuity(wire).get("h02_state") or {}
            snapshot = view.get("self_snapshot") or {}
            sent.append(dict(value=available(view), source=view.get("source"),
                             authority=snapshot.get("authority"), request=packet.envelope["request"]))
            body = quote(json.dumps({"value": json.dumps(sent[-1]["value"])}))
            return bash(f"printf '%s' {body} > {destination}\nFINAL='Recorded the shown local capability.'")

        async with self.environment(mode, calls=8, scheduling=scheduling) as (j, target, g, provider):
            grant = g.grant.fingerprint
            provider.respond = respond
            witness = Threads(j).open("Observe capability without committing the active test workset")

            def sample():
                self.clock.advance(PLAN["sample_step_ms"])
                self.assertIsNotNone(g.dynamics.tick())
                return j.get("cursor", g.dynamics.id, required=True)

            def current(thread):
                result = present(g, thread, ["synthetic"], include_self=True)
                return available(result[0] if result else None)

            cursor = sample()
            before = current(target)
            async with Host(g, self.native) as host:
                if arm == "attach_before_sample":
                    cursor = sample()
                model = cursor.data.get("self_model")
                signed = model["actions"]["local_shell"]["available"] if model else "absent"
                attached = host.permitted("monolith")
                compiled = current(target)
                result = await host.step(target)
                self.assertEqual(len(sent), 1, result.errors)
                with self.open() as runtime:
                    ref = runtime.probe(output.name, "value")
                    observation = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
            after = current(witness)
            await g.control("stop", "monolith")
            with self.assertRaises(Rejected) as denied:
                await host.step(target)
            readback = observation["payload"]["detail"]
            unit = j.get("unit", sent[0]["request"], required=True)
            actions = j.items("action").values()
            write(dict(arm=arm, before=before, signed=signed, compiled=compiled, sent=sent[0],
                       after=after, attached=attached, cursor=cursor.ref,
                       readback=json.loads(readback["value"]), readback_ref=ref,
                       readback_hash=readback["sha256"], observer=observation["producer"],
                       denied=str(denied.exception), calls=len(provider.calls),
                       publications=sum(bool(verified_publication(row.data)) for row in actions),
                       external=int(provider.external), presented=unit.data["presented"] is not None,
                       accounting=unit.data["accounting"], unit=unit.ref, pending=bool(g.ledger.pending()),
                       grant=g.grant.fingerprint == grant, replay=replay(self.control).checksum() == j.checksum()))
