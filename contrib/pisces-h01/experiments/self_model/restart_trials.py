"""Collect raw restart and attribution evidence for restart_score."""
import os
from pathlib import Path
import tempfile
import unittest

from continuity_fixture import AsyncCase
from native import BASE, Native
from test_dual_vault import logs, run
from test_managed_native import bash
from test_public_tools import command

from pisces_h01 import library, public_read
from pisces_h01.codec import canonical
from pisces_h01.config import Control
from pisces_h01.continuity.journal import parents
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.public import ReadLease, read_outcomes
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.self_model import directly_read_effect
from pisces_h01.continuity.threads import Threads
from pisces_h01.runtime import session
from sandbox import sealed, vault


def record(row):
    if path := os.getenv("PISCES_RESTART_TRACE"):
        with Path(path).open("a", encoding="utf-8") as f:
            f.write(canonical(row) + "\n")


class StoppedRestore(unittest.TestCase):
    def test_vault_preserves_history_and_requires_current_observations(self):
        with tempfile.TemporaryDirectory() as directory:
            slot = Path(directory).resolve() / "slot"
            profile = "offline-h01"

            def dispatch(phase, prior=None, create=False):
                with vault.locked(slot, profile, create) as (_, guard), sealed.scratch(slot) as (home, data):
                    env = dict(sealed.BASE_ENV, HOME=str(home), TMPDIR="/tmp")
                    cmd = sealed.controller(home, "local-resume", checkpoints=data)
                    program = "/repo/contrib/pisces-h01/experiments/self_model/restart_worker.py"
                    result = run(cmd[:cmd.index(str(sealed.PROGRAM))] + [program],
                                 {"guard": guard, "phase": phase, "prior": prior}, env)
                    if phase != "inspect":
                        run(sealed.controller(home, "local-resume", checkpoints=data, save=True), None, env)
                    return result

            original = dispatch("initial", create=True)
            prefix = logs(slot, 1)
            inspected = dispatch("inspect")
            result = dispatch("restore", original)
            self.assertTrue(logs(slot, 2).startswith(prefix))
            self.assertEqual(logs(slot, 1), prefix)
            record(dict(case="restore", original=original, stopped=dict(
                root=inspected["root"], digest=inspected["continuity_digest"],
                ready=inspected["ready"], new_calls=inspected["new_calls"],
                new_effects=inspected["new_effects"]), **result))


class BrokerAttribution(AsyncCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.home = Path(d.name)
        self.native = Native(self.home, personal=True)
        self.addCleanup(self.native.stop)
        self.control = Control.create(self.home/"private", self.native.id, self.native.root,
                                      {"h01_enabled": True})
        (self.native.id/"library").mkdir(mode=0o700)

    def test_native_read_positive_and_wrong_source_controls(self):
        class OfflineWeb:
            limit = 3

            def perform(self, obj):
                if obj["index"] == 2:
                    return public_read.failure("denied")
                return dict(status="ok", untrusted=True, url="https://example.org/inventory",
                            title="Observatory test inventory", text="A fictional test instrument.",
                            page=1, links=[], more=False, truncated=False)

        with session(self.control) as runtime:
            runtime.drain()
            library.offer(runtime, "Fictional astronomical instruments.", [], 1, public_reads=3)
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()

        async def scenario(journal, thread, gate, provider):
            receipts = []
            client = ReadLease(gate, OfflineWeb())
            gate.compiler.horizon.public = client
            async with Host(gate, self.native, public=client) as host:
                async def respond(_packet, _activity, _wire):
                    return bash(command("search", query="astronomical test inventory") + "\nFINAL=done")

                provider.respond = respond
                for subject in (thread, Threads(journal).open("Second inventory"),
                                Threads(journal).open("Independent inventory")):
                    finished = await host.step(subject)
                    ident, = finished.jobs
                    row = journal.get("action", ident, required=True)
                    outcomes = read_outcomes(row.data, parents(journal.events[row.ref], journal.detail(row.ref)))
                    self.assertEqual(len(outcomes), 1)
                    read, = outcomes
                    receipts.append((ident, read, outcomes[read]))
                self.assertEqual(client.used, 3)
                one, two, denied = receipts
                path = area / "instrument.json"
                path.write_text('{"owner":"operator"}', encoding="utf-8")
                with session(self.control) as runtime:
                    outside = runtime.probe("instrument.json", "owner")
                positive = directly_read_effect(gate, one[0], one[1])
                negative = {
                    "denied": directly_read_effect(gate, denied[0], denied[1]),
                    "different_action": directly_read_effect(gate, one[0], two[1]),
                    "outside_file": directly_read_effect(gate, one[0], outside),
                }
                gate.controls.stop("pause")
                negative["revoked"] = directly_read_effect(gate, one[0], one[1])
                record(dict(case="attribution", positive=positive["attribution"] if positive else None,
                            positive_refs=positive["refs"] if positive else [],
                            negative=negative, broker_reads=client.used, receipts=receipts,
                            external_ref=outside))

        self.drive(scenario, web_reads=3, calls=5, scheduling=Scheduling(image_cognition=True),
                   options={"workspace": True, "local_read_trials": True})
