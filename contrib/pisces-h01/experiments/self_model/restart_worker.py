"""Synthetic-only helper for the existing sealed controller's disposable scratch."""
import asyncio
from contextlib import closing
from dataclasses import replace
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path[:0] = ["/repo/contrib/pisces-h01", "/repo/contrib/pisces-h01/tests"]

from continuity_fixture import Provider, invoke
from test_multi_reflections import settings
from test_workspace import continuity
from pisces_h01 import budget
from pisces_h01.codec import canonical, millis, parse, require
from pisces_h01.config import Control
from pisces_h01.continuity.cognitiond import maintenance
from pisces_h01.continuity.gateway import Gateway
from pisces_h01.continuity.journal import Journal, replay, uuid4
from pisces_h01.continuity.ledger import bound_receipt
from pisces_h01.continuity.policy import Backend, Controls, Grant
from pisces_h01.continuity.self_model import elected_regulation
from pisces_h01.continuity.threads import Threads
from pisces_h01.store import connect, value
from sandbox import continuity_vault as cv, vault

GOAL = "Check the fictional observatory inventory"


def check_state(gate, thread):
    journal = gate.j
    cursor = journal.get("cursor", gate.dynamics.id, required=True).data
    model = cursor["self_model"]
    workspace = gate.compiler.workspace
    board = journal.get("cursor", "board", required=True)
    return dict(
        self_disk=model["metrics"]["free_bytes"]["value"],
        confidence=model["metrics"]["free_bytes"]["confidence"],
        h02_disk=cursor["state"]["disk_risk"],
        resource_ref=cursor["state"]["resource_ref"],
        prediction_refs=model["profiles"]["codex"]["output_tokens"]["refs"],
        prediction_count=len(model["profiles"]["codex"]["output_tokens"]["refs"]),
        measurement=model["sample"],
        ownership=model["continuity"]["ownership"],
        horizon=workspace.horizon(thread)["values"]["sensors"],
        board=board.data["pressure"],
        soma_cards=[journal.get("workspace", key).data["content"]["refs"]
                    for key in board.data["selected"]
                    if journal.get("workspace", key).data["content"]["kind"] == "soma"],
        elected=bool(elected_regulation(workspace)),
        used=gate.ledger.report()["used"],
    )


async def operate(control, guard, seq, earlier):
    journal = Journal(control)
    fixture = settings()
    scheduling = replace(fixture["scheduling"], h02_dynamics=True, self_model=True)
    profile = Backend("codex", "gpt-offline-terra", "codex_ephemeral", 4,
                      ("synthetic",), max_output=1024)
    wire = Provider(profile)

    async def respond(packet, _activity, _request):
        return bound_receipt(packet, "completed", effective=packet.envelope["effort"],
                             activity=uuid4(), response="FINAL='Checked.'",
                             usage=dict(in_tok=120, out_tok=90 if not earlier else 70), retries=0)
    wire.respond = respond
    option = Grant(uuid4(), millis()+120_000, 120_000, 4, "codex",
                   (profile, fixture["extra"][0].profile), mode="active",
                   receive=1024, scheduling=scheduling)

    with journal.owner(guard["instance"], option.id, domain="synthetic",
                       policy=dict(fingerprint=option.fingerprint)):
        threads = Threads(journal)
        gate = Gateway(journal, Controls(option),
                       {"codex": wire, "deepseek": fixture["extra"][0]}, **fixture["options"])
        async with gate:
            if earlier:
                thread = earlier["thread"]
                old_packet = journal.get("unit", earlier["request"], required=True).data
                require(gate.dynamics.tick() is not None, "cold_dynamics")
                await gate.compiler.workspace.update()
                before = check_state(gate, thread)
                before.update(old_packet_valid=gate.valid(old_packet), old_cap_paused=earlier["paused"])
            else:
                thread = threads.open("Fictional observatory inventory", delta={
                    "goal": GOAL, "open": ["Mirror", "Filter"]})

            require(not maintenance(journal, scheduling, gate.controls)["backlog"], "projection")
            request = None
            for _ in range(1 if earlier else 2):
                result = await gate.submit(invoke(thread, preferred_backend="codex"))
                require(result.usable, "offline_request")
                request = result.id

            require(gate.dynamics.tick() is not None, "fresh_dynamics")
            await gate.compiler.workspace.update()
            refreshed = check_state(gate, thread)
            work = threads.get(thread)[1]
            refreshed.update(root=control.root, grant=journal.grant, epoch=journal.epoch,
                             thread=thread, request=request, work_ref=work.ref,
                             ordinary=continuity(wire.calls[-1][1])["focus"]["goal"],
                             request_receipt=journal.get("unit", request, required=True).ref,
                             actions=len(journal.items("action")), usable=result.usable,
                             wire_calls=len(wire.calls))
            if earlier:
                refreshed["old_packet_valid"] = gate.valid(old_packet)

        cv.checkpoint(journal, guard, seq+1, option.policy_version, ["synthetic"])
        refreshed["digest"] = journal.checksum()
    budget.pause(control.directory)
    refreshed["replay_matches"] = replay(control).checksum() == refreshed["digest"]
    return dict(before=before, after=refreshed) if earlier else refreshed


def main():
    home = Path(os.environ["HOME"])
    data = Path("/checkpoints")
    require(os.geteuid() and home == Path.cwd() and home.parent == Path("/tmp")
            and data.is_mount(), "sealed")
    info = parse(sys.stdin.buffer.read(8192))
    guard = info["guard"]
    require(home.name == "h01-"+guard["instance"], "scope")
    seq = vault.generation(data)
    if info["phase"] == "inspect":
        vault._copy(data/f"v{seq}", home)
        print(canonical(cv.inspect(Control(home/"private"), guard, seq)))
        return
    vault.restore(home, data, seq == 0)
    control = Control(home/"private")
    prior = info.get("prior")
    if prior:
        with closing(connect(control.directory / f"closed-{seq}.sqlite", read_only=True)) as db:
            prior["paused"] = value(db, "SELECT paused FROM cap") == 1
    budget.create(control.directory, "offline-h01", max_calls=6 if prior else 1,
                  max_seconds=120, max_output=1024)
    print(canonical(asyncio.run(operate(control, guard, seq, prior))))


if __name__ == "__main__":
    main()
