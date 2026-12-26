"""Exercise the native owner and outer relay with one authorized synthetic request."""
import asyncio
from copy import deepcopy
from dataclasses import replace
import json
import os
from pathlib import Path
import socket
from types import SimpleNamespace

from deep_fixture import chat
from pisces_h01.codec import canonical, parse
from pisces_h01.continuity.journal import uuid4
from pisces_h01.continuity.providers import secure_http as wire
from pisces_h01.continuity.providers.deepseek import DeepSeek
from sandbox import deep_autonomy
from support import Case
from test_managed_native import bash


class LocalAuthority(deep_autonomy.Authority):
    def simulate(self, meta, body, number):
        return chat(bash("printf '%s' checked >> observed.marker\nFINAL='synthetic publication'"))


class WindowReceipts(Case):
    def test_sealed_projections_and_independent_wire_receipts(self):
        async def run():
            inbox = self.home / "outer"
            inbox.mkdir()
            entry = LocalAuthority(inbox, uuid4(), None, deep_autonomy.PEAK_CAP, live=False)
            p = replace(entry.grant.backends["deepseek"], limit=1)
            entry.grant = replace(entry.grant, calls=1, profiles=(p,))
            entry.ready = True
            left, right = socket.socketpair()
            child_in, child_out = right.makefile("rb"), right.makefile("wb")
            reader, writer = await asyncio.open_connection(sock=left)
            ctrl = SimpleNamespace(stdin=writer, stdout=reader)
            link = wire.Pipe(child_in, child_out, entry.grant, live=False)

            async def relay():
                while True:
                    tag, raw = await entry.receive(reader)
                    if tag == b"F":
                        return parse(raw)
                    self.assertEqual(tag, b"M")
                    kind, body = await entry.receive(reader)
                    self.assertEqual(kind, b"B")
                    await entry.relay(ctrl, parse(raw), body)

            task = asyncio.create_task(relay())
            try:
                result = await deep_autonomy.run_owner(
                    self.native, self.control, entry.grant, DeepSeek(p, link), None,
                    lambda row: wire.emit(child_out, b"T", row), lambda: None,
                )
                wire.emit(child_out, b"F", result)
                self.assertEqual(await task, result)
            finally:
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
                child_out.close()
                child_in.close()
                right.close()
                writer.close()
                await writer.wait_closed()

            trace = [json.loads(line) for line in entry.trace.read_text().splitlines()]
            terminal, = [index for index, row in enumerate(trace) if row["kind"] == "compute.terminal"]
            projection = getattr(entry, "receipt_report", None)
            marker = self.native.work / "observed.marker"
            observations = []
            for arm in ("aligned", "wrong_request", "wrong_usage", "wrong_role", "wrong_closure",
                        "duplicate_terminal", "unsigned_close", "missing_trace"):
                evidence, summary = deepcopy(trace), dict(result)
                unit, = evidence[terminal]["details"]["units"]
                if arm == "wrong_request":
                    unit["request"] = uuid4()
                elif arm == "wrong_usage":
                    unit["receipt"]["usage"]["cached"] -= 1
                    unit["receipt"]["usage"]["uncached"] += 1
                elif arm == "wrong_role":
                    unit["role"] = "auxiliary"
                elif arm == "wrong_closure":
                    summary["phase"] = "money_limit"
                elif arm == "duplicate_terminal":
                    evidence.insert(terminal + 1, deepcopy(evidence[terminal]))
                elif arm == "unsigned_close":
                    evidence = [row for row in evidence if row["kind"] not in ("runtime.closed", "runtime.stopped")]
                entry.trace = inbox / f"{arm}.jsonl"
                if arm != "missing_trace":
                    entry.trace.write_text("".join(canonical(row) + "\n" for row in evidence))
                checked = projection(summary["phase"]) if projection else None
                previously_clean = not summary["failures"] and summary["model_input_presentations"] == len(entry.rows)
                observations.append(dict(arm=arm, report=checked,
                    accepted=previously_clean and (checked is None or checked["status"] == "MATCHED"),
                    phase=summary["phase"], reservations=len(entry.rows),
                    headroom=entry.money_report()["remaining_micro_cny"],
                    peak=p.price(p.max_input, p.max_output), readback=marker.read_text(),
                    external=link.external))

            with Path(os.environ["PISCES_PROVIDER_RESOURCE_TRACE"]).open("a", encoding="utf-8") as f:
                for row in observations:
                    f.write(canonical(row) + "\n")
            if raw := os.environ.get("PISCES_SELF_TRACE"):
                Path(raw).write_text("".join(canonical(row) + "\n" for row in trace))
                Path(raw).with_name("outer.json").write_text(canonical(entry.rows) + "\n")

        asyncio.run(asyncio.wait_for(run(), 35))
