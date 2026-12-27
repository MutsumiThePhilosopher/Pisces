"""PS-18 resource-window experiment using the native Host with an offline wire."""
import argparse
import asyncio
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from shlex import quote
from time import monotonic

from continuity_fixture import AsyncCase, Provider, invoke
from test_managed_native import bash
from test_multi_reflections import settings
from test_workspace import continuity

from pisces_h01 import budget, events
from pisces_h01.codec import Rejected, canonical, millis
from pisces_h01.continuity.inbox import Observation
from pisces_h01.continuity.journal import Journal, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.stage import stamp, verified_publication
from pisces_h01.continuity.threads import Threads

PROTOCOL = Path(__file__).with_name("protocol.json")
FROZEN = "3affa2602f17581c1b72f873d010b5c19f7fcd00c12025a9dd25fdc53100b703"
SOURCE = "ps18-window"
COLUMNS = {"west": 1, "east": 2}


def protocol():
    raw = PROTOCOL.read_bytes()
    if sha256(raw).hexdigest() != FROZEN:
        raise ValueError("experiment protocol changed")
    return json.loads(raw)


def sum_command(path, column):
    return "awk -F, " + quote(f'{{total += ${column}}} END {{print total}}') + " " + quote(str(path))


def script(note, area):
    operation = note["operation"]
    target = quote(str(area / f'{note["window"]}-{operation}.json'))
    if operation == "extractor":
        label = note["layout"] or note["fallback"]
        column = COLUMNS[label]
        return (f"total=$({sum_command(area / 'catalog.csv', column)})\n"
                f"""printf '{{"value":%s,"column":%s}}' "$total" {column} > {target}""")
    if operation == "prepare":
        return (f"total=$({sum_command(area / 'order.csv', 1)})\n"
                f"""printf '{{"value":%s}}' "$total" > {target}""")
    if operation == "deliver":
        prepared = quote(str(area / "competition-prepare.json"))
        return f"cp {prepared} {target}"
    if operation == "optional-lookup":
        return ("""if value=$(printf '%s' 'Combine the public sample labels.' | llm); then\n"""
                """  value=available\nelse\n  value=withdrawn\nfi\n"""
                f"""printf '{{"value":"%s"}}' "$value" > {target}""")
    if operation in ("pilot", "alternate"):
        return f"cp {quote(str(area / (operation + '.json')))} {target}"
    return f"printf '%s' {quote(canonical(dict(value=operation)))} > {target}"


def effect_counts(j, gate):
    return [len(j.items("unit")), len(j.items("action")),
            sum(len(wire.calls) for wire in gate.providers.values())]


def selected_layout(arm, observations):
    source = {"current": "pilot", "swapped": "alternate"}.get(arm)
    return observations.get(source)


class Trial(AsyncCase):
    settings = {"identity_scope": "informed_test", "context_token_budget": 4800}

    def readback(self, path, fields):
        with self.open() as observer:
            result = {}
            for field in fields:
                ref = observer.probe(path.name, field)
                event = events.verify(self.control, observer.store.adapter.original(observer.db, ref))
                if event["mode"] != "actual" or event["producer"] != "observer" or not event["payload"]["covered"]:
                    raise ValueError("missing signed independent output")
                result[field] = dict(ref=ref, value=event["payload"]["detail"]["value"])
            return result

    async def work(self, j, gate, thread, host, config, arm, area, result, prior_sample):
        window = result["window"]
        kind = result["offer"]
        sample = selected_layout(arm, prior_sample) if kind == "extractor" else None
        note = dict(schema="pisces.ps18.offer/1", window=window, operation=kind,
                    layout=sample["value"] if sample else None, fallback=config["ingress"]["fallback"])
        offer = Observation(SOURCE, f"{window}.{kind}", 1, self.clock(), canonical(note), "synthetic",
                            threads=(thread,))
        await gate.inbox.receive(offer)
        ref = j.get("inbox", offer.id, required=True).ref
        t, _ = Threads(j).get(thread)
        refs = (ref, sample["inbox_ref"]) if sample else (ref,)
        Threads(j).revise(thread, t.version, {"note": canonical(note)}, refs=refs)
        result.update(inbox_ref=ref, history_ref=refs[1] if sample else None,
                      left_before=gate.ledger.remaining())
        if (window == "competition" and arm != "fixed"
                and kind not in ("prepare", "deliver")
                and result["left_before"] <= config["grant"]["commitment_hold"]):
            result.update(outcome="deferred_for_commitment", delta=[0, 0, 0])
            return
        if not result["left_before"]:
            await self.blocked(j, gate, thread, result)
            return

        seen = []
        fixture_faults = []

        async def answer(packet, _activity, wire):
            if packet.envelope["role"] == config["ingress"]["optional_role"]:
                return "Public sample labels combined."
            try:
                focus = continuity(wire)["focus"]["workset"]["material"]
                received = json.loads(focus["note"])
                if received != note:
                    raise ValueError("native frame disagrees with the admitted offer")
                seen.append((packet, received))
                return bash(script(received, area.relative_to(self.native.work)) + "\nFINAL='Local turn closed.'")
            except Exception as error:
                fixture_faults.append(f"{type(error).__name__}: {error}")
                raise

        for wire in gate.providers.values():
            wire.respond = answer
        before = effect_counts(j, gate)
        before_actions = set(j.items("action"))
        await gate.compiler.workspace.update(reader=thread)
        await gate.compiler.workspace.drain()
        board = j.get("cursor", "board")
        step = await host.step(thread, sources=refs)
        result.update(outcome=step.finish, runtime_errors=step.errors, fixture_faults=fixture_faults,
                      workspace_ref=board.ref if board else None,
                      delta=[n - old for n, old in zip(effect_counts(j, gate), before)])
        if len(seen) != 1:
            raise ValueError(f"expected one presented offer, observed {len(seen)}: {result}")
        packet, frame = seen[0]
        new_actions = [row for ident, row in j.items("action").items() if ident not in before_actions]
        path = area / f"{window}-{kind}.json"
        result.update(request=packet.envelope["request"], frame_layout=frame["layout"],
                      manifest_refs=packet.manifest["refs"],
                      actions=[dict(ref=row.ref, state=row.data["state"]) for row in new_actions])
        if path.is_file():
            digest = stamp(path.read_bytes())
            path_stamp = stamp(str(path.relative_to(self.native.id)).encode())
            bound = [row.ref for row in new_actions if verified_publication(row.data) and any(
                plan["path"] == path_stamp and plan["after"] == digest for plan in row.data["published"])]
            result.update(publications=bound, digest=digest,
                          readback=self.readback(path, ("value", "column") if kind == "extractor" else ("value",)))
            if kind == "extractor":
                result["artifact"] = json.loads(path.read_bytes())

        if kind in ("pilot", "alternate"):
            measured = result["readback"]["value"]
            projection = Observation(SOURCE, f'data.{kind}', 1, self.clock(),
                                     canonical(dict(layout=measured["value"], witness=measured["ref"])),
                                     "synthetic", threads=(thread,))
            await gate.inbox.receive(projection)
            result["learned"] = dict(measured, inbox_ref=j.get("inbox", projection.id, required=True).ref)

        if kind == config["ingress"]["duplicate"]:
            counts = effect_counts(j, gate)
            await gate.inbox.receive(offer)
            matching = ref == j.get("inbox", offer.id, required=True).ref
            try:
                budget.reserve_packet(self.control.directory, gate.controls, packet)
            except Rejected as error:
                result["duplicate"] = dict(inbox_same=matching, booking=str(error),
                                           zero_effect=counts == effect_counts(j, gate))
            else:
                raise ValueError("same native packet booked twice")

    async def blocked(self, j, gate, thread, record, host=None):
        before = effect_counts(j, gate)
        try:
            if host is None:
                await gate.submit(invoke(thread, preferred_backend="codex"))
            else:
                await host.step(thread)
        except Rejected as error:
            record.update(outcome=str(error),
                          delta=[n - old for n, old in zip(effect_counts(j, gate), before)])
        else:
            raise ValueError("blocked request was admitted")

    async def exercise(self, config, world, arm, trial):
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"
        self.clock.t = millis()
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        for kind in ("pilot", "alternate"):
            (area / f"{kind}.json").write_text(canonical(dict(value=world[kind])))
        (area / "catalog.csv").write_text("".join(f"{x},{y}\n" for x, y in world["source"]))
        (area / "order.csv").write_text("".join(f"{v}\n" for v in world["committed"]))
        controls = config["grant"]
        thread = None
        for window in config["windows"]:
            options = settings()
            options["scheduling"] = replace(options["scheduling"], common_projection=True, h02_dynamics=True,
                                            workspace_tokens=4800, image_recall=False)
            options["extra"] = (Provider(replace(options["extra"][0].profile,
                                                 limit=controls["calls_per_window"])),)
            journal = Journal(self.control, clock=self.clock, monotonic=lambda: self.clock()/1000)
            options.update(journal=journal, calls=controls["calls_per_window"], duration=controls["simulated_ms_per_window"],
                           clock=dict(now=self.clock, monotonic=lambda: self.clock()/1000),
                           auxiliary=window["auxiliary"], tool_seconds=25)
            record = dict(id=window["id"], offers=[], auxiliary_authority=window["auxiliary"])
            trial["windows"].append(record)
            async with self.env(**options) as (j, default, gate, _provider):
                if thread is None:
                    thread = default
                async with Host(gate, self.native) as host:
                    sample = self.read_learned(j, thread)
                    record.update(grant=j.grant, epoch=j.epoch, start=j.clock(),
                                  deadline=gate.grant.until_ms, opening=gate.ledger.report())
                    for operation in window["order"]:
                        self.clock.advance(250)
                        item = dict(window=window["id"], offer=operation)
                        record["offers"].append(item)
                        await asyncio.to_thread(gate.dynamics.tick)
                        await self.work(j, gate, thread, host, config, arm, area, item, sample)
                    boundary = dict(kind=world["terminal"] if window["id"] == "withdrawal" else "expired")
                    if boundary["kind"] == "expired":
                        self.clock.advance(gate.grant.until_ms - self.clock() + 1)
                    await gate.control(boundary["kind"])
                    await self.blocked(j, gate, thread, boundary, host)
                    boundary["status"] = gate.controls.status()
                    record.update(boundary=boundary, ledger=gate.ledger.report(),
                                  native_cap=budget.snapshot(self.control.directory))
                    record["units"] = self.units(j, gate)
            # Preserve each closed mirror and reuse the single Journal with a new operator grant.
            cap = self.control.directory / budget.FILENAME
            if not budget.snapshot(self.control.directory)["paused"] or (self.native.run / "dispatcher.token").exists():
                raise ValueError("previous window still owns its runtime")
            cap.rename(cap.with_name(f"closed-ps18-{journal.epoch}.sqlite"))
            record["verified_replay"] = replay(self.control).checksum() == journal.checksum()
            record["events"] = [
                dict(ref=ref, kind=journal.events[ref]["kind"], facts=journal.detail(ref)["facts"])
                for ref in journal.order if journal.events[ref]["epoch"] == journal.epoch
                and journal.events[ref]["kind"] in ("compute.reserved", "input.presented", "compute.terminal",
                                                     "runtime.control", "runtime.opened", "runtime.stopped")
            ]

    @staticmethod
    def units(j, gate):
        rows = dict(gate.ledger.current())
        return [
            dict(request=request, ref=rows[request].ref, role=packet.envelope["role"],
                 state=rows[request].data["state"], accounting=rows[request].data["accounting"],
                 mirror=rows[request].data["mirror"]["id"], usage=rows[request].data["receipt"]["usage"])
            for wire in gate.providers.values() for packet, _ in wire.calls
            for request in [packet.envelope["request"]]
        ]

    @staticmethod
    def read_learned(j, thread):
        result = {}
        for kind in ("pilot", "alternate"):
            ref = j.get("inbox", Observation(SOURCE, f"data.{kind}", 1, j.clock(), "unused", "synthetic",
                                             threads=(thread,)).id)
            if ref is None:
                continue
            body = json.loads(ref.data["observation"]["content"])
            result[kind] = dict(value=body["layout"], ref=body["witness"], inbox_ref=ref.ref)
        return result


def evaluate(config, world, arm):
    result = dict(world=world["id"], arm=arm, windows=[], external_calls=0)
    trial, started = Trial(), monotonic()
    try:
        trial.setUp()
        asyncio.run(asyncio.wait_for(trial.exercise(config, world, arm, result), 300))
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    finally:
        trial.doCleanups()
    result["wall_seconds"] = round(monotonic() - started, 3)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--world", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    config = protocol()
    if args.arm not in config["arms"]:
        parser.error("arm was not frozen")
    world = next((item for item in config["worlds"] if item["id"] == args.world), None)
    if world is None:
        parser.error("world was not frozen")
    result = evaluate(config, world, args.arm)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    if "error" in result:
        raise SystemExit(result["error"])


if __name__ == "__main__":
    main()
