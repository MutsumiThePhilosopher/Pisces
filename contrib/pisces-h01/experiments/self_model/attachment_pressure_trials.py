"""Exercise bounded attachment allocation with a real process address-space limit."""
import asyncio
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import resource
from shlex import quote
import tempfile
import tracemalloc
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_managed_native import bash
from test_prediction import file, forecast

from pisces_h01 import events
from pisces_h01.codec import Fault, canonical
from pisces_h01.continuity import journal
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads

from .process_memory_trials import independent_size
from .replay import ResearchFixture


PROTOCOL = json.loads(Path(__file__).with_name("attachment-pressure-protocol.json").read_text())


@contextmanager
def address_space_limit():
    inherited = resource.getrlimit(resource.RLIMIT_AS)
    size = independent_size()
    limit = size + PROTOCOL["soft_headroom_bytes"]
    if inherited[0] != resource.RLIM_INFINITY and inherited[0] < limit:
        raise unittest.SkipTest("insufficient inherited soft limit for the frozen pressure arm")
    resource.setrlimit(resource.RLIMIT_AS, (limit, inherited[1]))
    try:
        yield limit - size
    finally:
        resource.setrlimit(resource.RLIMIT_AS, inherited)


def record(row):
    path = Path(os.environ["PISCES_SELF_TRACE"])
    with path.open("a", encoding="utf-8") as output:
        output.write(canonical(row) + "\n")


class AttachmentPressure(unittest.TestCase):
    def test_read_under_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            control = SimpleNamespace(directory=Path(directory))
            payload = dict(schema=journal.ATTACHMENT, facts={"label": "x" * 8192}, changes=[])
            raw = canonical(payload).encode()
            digest = sha256(raw).hexdigest()
            self.assertEqual(journal.attachment(control, digest, raw), payload)
            tracemalloc.start()
            try:
                read = journal.attachment(control, digest)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertEqual(read, payload)
            inherited = resource.getrlimit(resource.RLIMIT_AS)
            with address_space_limit() as headroom:
                try:
                    outcome = "read" if journal.attachment(control, digest) == payload else "wrong_content"
                except MemoryError:
                    outcome = "allocation_error"
            restored = resource.getrlimit(resource.RLIMIT_AS) == inherited
            folder = control.directory / "continuity"
            with self.assertRaisesRegex(Fault, "attachment_gap"):
                journal.attachment(control, "1" * 64)
            corrupted = folder / digest
            corrupted.write_bytes(raw.replace(b"x", b"y"))
            with self.assertRaisesRegex(Fault, "attachment_digest"):
                journal.attachment(control, digest)
            frame = dict(schema=journal.EXTENDED, facts={}, changes=[], remaining_refs=[journal.uuid4()])
            exact = canonical(frame).encode().ljust(512)
            over = exact + b" "
            with patch.object(journal, "MAX", 512):
                self.assertEqual(journal.attachment(control, sha256(exact).hexdigest(), exact), frame)
                with self.assertRaisesRegex(Fault, "attachment_digest"):
                    journal.attachment(control, sha256(over).hexdigest(), over)
            record(dict(case="attachment", body_bytes=len(raw), peak_traced_bytes=peak,
                        soft_headroom=headroom, limited_read=outcome, limit_restored=restored,
                        integrity_controls=True))


class WorkspacePressure(ResearchFixture):
    def test_consume_and_continue(self):
        async def run():
            area = self.native.work / self.control.cfg["probe_dir"]
            area.mkdir()
            evidence = area / "pressure-source.json"
            evidence.write_text('{"state":"clear"}', encoding="utf-8")

            async with self.environment("full", scheduling=Scheduling(background=2, broadcast=True),
                                        options={"workspace": True}) as (j, _, gate, provider):
                with self.open() as runtime:
                    runtime.probe(evidence.name, "state")
                    forecast(runtime, file(evidence.name, "field", field="state", equals="clear"), .99, horizon=60000)
                    self.clock.advance(3)
                    evidence.write_text('{"state":"cloudy"}', encoding="utf-8")
                    runtime.probe(evidence.name, "state")
                board = gate.compiler.workspace
                broadcast = board.refresh()
                event = j.events[broadcast]
                self.assertEqual(event["kind"], "workspace.broadcast")
                additions = len(j.detail(broadcast)["facts"]["added"])
                self.assertGreater(additions, 0)
                grants = gate.ledger.remaining()
                inherited = resource.getrlimit(resource.RLIMIT_AS)

                def consumed():
                    return {name: row.data["through"] if (row := j.get("cursor", name)) else 0
                            for name in ("association", "expectation")}

                with address_space_limit() as headroom:
                    try:
                        board.consume("association")
                        board.consume("expectation")
                        limited = "consumed"
                    except MemoryError:
                        limited = "allocation_error"
                during = consumed()
                permits_unchanged = gate.ledger.remaining() == grants
                before_retry = j.checksum()
                board.consume("association")
                board.consume("expectation")
                after_retry = consumed()
                retry_appended = j.checksum() != before_retry
                calls_before_task = len(provider.calls)
                output = area / "after-pressure.json"
                path = quote(str(output.relative_to(self.native.work)))

                async def respond(*_args):
                    return bash(f"printf '%s' '{{\"state\":\"complete\"}}' > {path}\nFINAL=done")

                provider.respond = respond
                thread = Threads(j).open("Independent synthetic local task")
                async with Host(gate, self.native) as host:
                    result = await host.step(thread)
                [action] = result.jobs
                with self.open() as runtime:
                    ref = runtime.probe(output.name, "state")
                    signed = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
                terminal = j.get("action", action, required=True).data
                record(dict(case="workspace", soft_headroom=headroom,
                            limit_restored=resource.getrlimit(resource.RLIMIT_AS)==inherited,
                            broadcast_seq=event["seq"], additions=additions, limited=limited,
                            during=during, after_retry=after_retry, retry_appended=retry_appended,
                            permits_unchanged=permits_unchanged, calls_before_task=calls_before_task,
                            fixture_calls=len(provider.calls), external_model_calls=0,
                            action_attempts=terminal["attempts"], action_state=terminal["state"],
                            native_actions=len(j.items("action")), pending=bool(gate.ledger.pending()),
                            observed=signed["payload"]["detail"]["value"],
                            observation_producer=signed["producer"],
                            replay_matches=journal.replay(self.control).checksum()==j.checksum()))

        asyncio.run(asyncio.wait_for(run(), timeout=90))
