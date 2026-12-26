"""Collect EX-15 action and observation pairs under the native read broker."""
import asyncio
import json
import os
from pathlib import Path

from continuity_fixture import AsyncCase
from test_managed_native import bash
from test_public_tools import command

from pisces_h01 import events, library, public_read
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.public import ReadLease
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.self_model import directly_read_effect, recent_operation
from pisces_h01.continuity.threads import Threads
from pisces_h01.runtime import session

from .restart_trials import BrokerAttribution


class WebFixture:
    limit = 4

    def __init__(self, denied):
        self.denied = denied

    def perform(self, args):
        number = args["index"]
        if number == self.denied:
            return public_read.failure("denied")
        same = number != max(set(range(self.limit)) - {self.denied})
        return dict(status="ok", untrusted=True, url="https://example.org/inventory",
                    title="Synthetic instruments", text="Telescope" if same else "Barometer",
                    page=1, links=[], more=False, truncated=False)


class AttributionPanel(AsyncCase):
    setUp = BrokerAttribution.setUp

    def signed_event(self, runtime, ref):
        event = events.verify(self.control, runtime.store.adapter.original(runtime.db, ref))
        self.assertEqual((event["branch_id"], event["mode"]), (self.control.root, "actual"))
        return event

    def web_observation(self, index):
        with session(self.control) as runtime:
            received = runtime.db.execute(
                "SELECT id FROM events WHERE kind='web.received' ORDER BY seq"
            ).fetchall()
            self.assertEqual(len(received), index + 1)
            [ref] = received[-1]
            event = self.signed_event(runtime, ref)
            self.assertEqual((event["kind"], event["producer"]), ("h01.web.received", "observer"))
            [request] = event["causal_refs"]
            origin = self.signed_event(runtime, request)
            self.assertEqual((origin["kind"], origin["producer"]), ("h01.web.requested", "operator"))
            self.assertEqual(origin["payload"]["index"], index)
            return dict(ref=ref, request=request, source="broker_observer",
                        status=event["payload"]["status"], digest=event["payload"]["digest"])

    def file_observations(self):
        area = self.native.work / self.control.cfg["probe_dir"]
        area.mkdir()
        path, replacement = area/"reading.json", area/"operator.json"
        records = []
        for target in (path, replacement):
            target.write_text('{"label":"Telescope"}', encoding="utf-8")
            if target == replacement:
                replacement.replace(path)
            with session(self.control) as runtime:
                ref = runtime.probe(path.name, "label")
                event = self.signed_event(runtime, ref)
            self.assertEqual((event["kind"], event["producer"]), ("h01.observation.recorded", "observer"))
            self.assertEqual(event["causal_refs"], [self.control.root])
            records.append(dict(ref=ref, source="independent_file", status="ok",
                                digest=event["payload"]["detail"]["sha256"], inode=path.stat().st_ino))
        return records

    def run_panel(self, denied):
        with session(self.control) as runtime:
            runtime.drain()
            library.offer(runtime, "Fictional astronomical instruments.", [], 1, public_reads=4)
        checks, actions = [], []

        def pair(gate, action, observation, category):
            verdict = directly_read_effect(gate, action["id"], observation["ref"])
            checks.append(dict(category=category, action=action["id"],
                               observation=observation["ref"], verdict=verdict))

        async def respond(*_args):
            return bash(command("search", query="astronomical test inventory") + "\nFINAL=done")

        async def exercise():
            settings = dict(web_reads=4, calls=8, scheduling=Scheduling(image_cognition=True),
                            options={"workspace": True, "local_read_trials": True})
            async with self.env(**settings) as (journal, thread, gate, provider):
                client = ReadLease(gate, WebFixture(denied))
                gate.compiler.horizon.public = client
                provider.respond = respond
                async with Host(gate, self.native, public=client) as host:
                    subjects = [thread, *(Threads(journal).open(f"Instrument {n}") for n in range(1, 4))]
                    for index, subject in enumerate(subjects):
                        result = await host.step(subject)
                        [ident] = result.jobs
                        terminal = journal.get("action", ident, required=True)
                        observation = self.web_observation(index)
                        actions.append(dict(id=ident, receipt=terminal.ref, observation=observation,
                                            state=terminal.data["state"], attempts=terminal.data["attempts"],
                                            rc=terminal.data["rc"], projected=recent_operation(gate)))
                    files = self.file_observations()
                    valid = [row for row in actions if row["observation"]["status"] == "ok"]
                    for action in valid:
                        own = action["observation"]
                        for other in valid:
                            observation = other["observation"]
                            if action is other:
                                category = "bound"
                            elif own["digest"] == observation["digest"]:
                                category = "same_bytes_other_action"
                            else:
                                category = "different_bytes_other_action"
                            pair(gate, action, observation, category)
                    pair(gate, actions[denied], actions[denied]["observation"], "denied")
                    for observation in files:
                        pair(gate, valid[-1], observation, "operator_file")
                    await gate.control("stop", "monolith")
                    for action in valid:
                        pair(gate, action, action["observation"], "revoked")
                    original = dict(grant=gate.grant.id, epoch=journal.epoch, calls=len(provider.calls),
                                    broker_reads=client.used, pending=bool(gate.ledger.pending()),
                                    replay_matches=replay(self.control).checksum()==journal.checksum())
            async with self.env(**settings) as (journal, _, gate, provider):
                for action in valid:
                    pair(gate, action, action["observation"], "prior_owner")
                successor = dict(grant=gate.grant.id, epoch=journal.epoch, calls=len(provider.calls),
                                 replay_matches=replay(self.control).checksum()==journal.checksum())
            if path := os.getenv("PISCES_SELF_TRACE"):
                row = dict(world=denied, actions=actions, files=files, checks=checks,
                           original=original, successor=successor, external_model_calls=0)
                with Path(path).open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, sort_keys=True) + "\n")

        asyncio.run(asyncio.wait_for(exercise(), timeout=100))

    def test_denial_first(self):
        self.run_panel(0)

    def test_denial_second(self):
        self.run_panel(1)

    def test_denial_third(self):
        self.run_panel(2)

    def test_denial_last(self):
        self.run_panel(3)
