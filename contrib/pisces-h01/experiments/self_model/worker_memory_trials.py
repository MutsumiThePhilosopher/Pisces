"""Verified native worker memory failure and continuation on an existing grant."""
import asyncio
import json
from pathlib import Path
import resource
from shlex import quote

from test_managed_native import bash

from pisces_h01 import events
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.stage import verified_publication
from pisces_h01.continuity.threads import Threads

from .file_publication_trials import FilePublicationFixture
from .replay import write


PROTOCOL = json.loads(Path(__file__).with_name("worker-memory-protocol.json").read_text())
PROBE_PREFIX = "PS27_WORKER_PROBE "


def worker_probe(mapping):
    """Attempt a virtual mapping without committing any mapped pages."""
    return f"""
import json
import mmap
import resource
import sys

limit = resource.getrlimit(resource.RLIMIT_AS)[0]
if limit != {PROTOCOL["worker_limit_bytes"]}:
    raise SystemExit(76)
mapping = {mapping}
error = None
if mapping:
    try:
        with mmap.mmap(-1, mapping):
            pass
    except OSError as exc:
        error = exc.errno
sys.stdout.write("\\n{PROBE_PREFIX}" + json.dumps(dict(limit=limit, mapping=mapping, errno=error)) + "\\n")
raise SystemExit(75 if error is not None or not mapping else 0)
""".strip()


def terminal(journal, ident):
    row = journal.get("action", ident, required=True)
    event = journal.events[row.ref]
    return dict(ref=row.ref, kind=event["kind"], sequence=event["seq"], state=row.data["state"],
                thread=row.data["thread"], attempts=row.data["attempts"], exit=row.data["rc"],
                reason=row.data["reason"], pending=bool(row.data.get("pending")),
                effects=[effect["operation"] for effect in row.data["effects"]],
                publication=verified_publication(row.data))


class WorkerMemoryTrials(FilePublicationFixture):
    def trial(self, arm):
        setup = PROTOCOL["arms"][arm]
        staged_path = quote(str(self.target.relative_to(self.native.work)))
        next_path = self.area/"next.json"
        next_relative = quote(str(next_path.relative_to(self.native.work)))
        first_script = (f"printf '%s' '{{\"state\":\"attempted\"}}' > {staged_path}\n"
                        f"/usr/bin/python3 -IS -c {quote(worker_probe(setup['mapping_bytes']))}\n"
                        "FINAL='Observed the worker.'")
        second_script = f"printf '%s' '{{\"state\":\"continued\"}}' > {next_relative}\nFINAL='Local task complete.'"

        async def run():
            supervisor = resource.getrlimit(resource.RLIMIT_AS)
            async with self.environment("full", calls=6) as (journal, thread, gate, provider):
                anchor = (journal.epoch, gate.grant.id)
                other = Threads(journal).open("Independent synthetic file task")
                sent_first = False

                async def respond(packet, _activity, _wire):
                    nonlocal sent_first
                    if packet.envelope["thread"] == other:
                        return bash(second_script)
                    if sent_first:
                        return bash("FINAL='Recorded the worker outcome.'")
                    sent_first = True
                    return bash(first_script)

                provider.respond = respond
                initial = self.observe()
                async with Host(gate, self.native) as host:
                    first = await host.step(thread)
                    first_action = terminal(journal, first.jobs[0])
                    closing = [terminal(journal, job) for job in first.jobs[1:]]
                    after = self.observe()
                    blocked_before_continuation = bool(gate.controls.status("monolith"))
                    second = await host.step(other)
                    second_action = terminal(journal, second.jobs[0])
                    self.assertEqual(len(second.jobs), 1)
                steps = [step for step in self.native.rows("shell-output") if step.get("run_id") == first.run]
                matches = [(step, line.removeprefix(PROBE_PREFIX)) for step in steps
                           for line in step.get("stdout", "").splitlines()
                           if line.startswith(PROBE_PREFIX) and isinstance(step.get("exit"), int)]
                self.assertEqual(len(matches), 1, (
                    first_action, [(step.get("exit"), step.get("stdout", "")[:200],
                                    step.get("stderr", "")[:200]) for step in steps]))
                [(raw, probe)] = matches
                kernel = json.loads(probe)
                with self.open() as runtime:
                    ref = runtime.probe(next_path.name, "state")
                    signed = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
                write(dict(arm=arm, kernel=kernel,
                           worker_output=dict(ref=raw["step_id"], run_matches=raw["run_id"]==first.run,
                                              exit=raw["exit"]),
                           first=first_action, closing=closing, second=second_action,
                           readback_before=initial, readback_after=after,
                           next_observation=dict(value=signed["payload"]["detail"]["value"],
                                                 producer=signed["producer"], mode=signed["mode"]),
                           blocked_before_continuation=blocked_before_continuation,
                           same_owner=anchor==(journal.epoch, gate.grant.id),
                           supervisor_limit_restored=resource.getrlimit(resource.RLIMIT_AS)==supervisor,
                           pending=bool(gate.ledger.pending()),
                           replay_matches=replay(self.control).checksum()==journal.checksum(),
                           fixture_calls=len(provider.calls), real_model_calls=0))

        asyncio.run(asyncio.wait_for(run(), timeout=100))

    def test_allocation_failure(self):
        self.trial("allocation_failure")

    def test_matched_exit(self):
        self.trial("matched_exit")

    def test_bounded_success(self):
        self.trial("bounded_success")
