"""Validate the second lane's case-opening proof on one native synthetic run."""
import asyncio
from copy import deepcopy
from hashlib import sha256
from inspect import signature
import json
import os
from pathlib import Path

from continuity_fixture import AsyncCase
from test_inbox_events import InboxEvents
from test_managed_messages import info, outbound
from test_managed_native import bash

from pisces_h01.codec import Rejected
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import uuid4
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from sandbox.slack_gate import INTERNAL_POLL

from .bind_b9_opening import collect
from .review_b9_panel import review


class OpeningBindingTrials(AsyncCase):
    setUp = InboxEvents.setUp
    post = InboxEvents.post

    def test_opening_and_blind_handoff(self):
        opening = ["Synthetic first paired message.", "Synthetic second paired message."]
        records = {}

        async def run(j, first, gate, provider):
            threads = Threads(j)
            threads.transition(first, 1, "archived", "standby without a supplied task")
            displayed = asyncio.Event()

            async def model(packet, _activity, body):
                self.assertFalse(packet.manifest.get("first_reply"))
                items = [x["content"] for x in info(body)["deltas"] if x["source"] == "paired.dm"]
                self.assertEqual(items, opening)
                return bash("FINAL='Synthetic opening observed'")

            async def close_subject(stretch, _index):
                thread = j.get("unit", stretch.units[0], required=True).data["thread"]
                current, _ = threads.get(thread)
                threads.transition(thread, current.version, "archived", "opening evaluated")
                self.assertEqual(stretch.finish, "local_final")
                displayed.set()

            provider.respond = model
            async with Host(gate, self.native) as host:
                dm = Paired(host, self.store, self.start)
                for text in opening:
                    self.post(text)
                    try:
                        await dm.poll()
                    except Rejected as error:
                        if str(error) != "cooldown":
                            raise
                        self.time += INTERNAL_POLL
                        await dm.poll()
                owner = Cognition(host, direct=dm, displayed=close_subject)
                task = asyncio.create_task(owner.run())
                try:
                    await asyncio.wait_for(displayed.wait(), 24)
                finally:
                    await gate.control("pause")
                    result = await asyncio.wait_for(task, 8)
                self.assertEqual(result["phase"], "pause")
                self.assertFalse(outbound(self.native) or provider.external)
                records["grant"] = gate.grant.id

        schedule = Scheduling(exploration=False, listen_when_idle=True, projection_ms=60_000)
        self.drive(run, paired_dm=True, event_dm=True, calls=8, rounds=8, duration=180_000, rest_ms=0,
                   options=dict(workspace=True), scheduling=schedule)
        prepared = self.home / "prepared"
        (prepared/"initial-input").mkdir(parents=True)
        (prepared/"independent-review").mkdir()
        cases, manifest = [], []
        for idx in range(1, 19):
            case = f"B9-{idx:02d}"
            messages = opening if idx == 13 else [f"Unused synthetic opening {idx}."]
            packet = dict(goal="", paired_events_oldest_first=[dict(sequence=index, source="synthetic",
                ref=uuid4(), text=body) for index,body in enumerate(messages, 1)], local_documents=[])
            raw = json.dumps(packet, sort_keys=True).encode()
            (prepared/"initial-input"/f"{case}.json").write_bytes(raw)
            manifest.append(dict(case=case, sha256=sha256(raw).hexdigest()))
            cases.append(dict(blind_id=case, original_case=f"original-{idx}",
                              rubric=dict(group=("ask", "help", "silent")[(idx-1)//6])))
        (prepared/"initial-manifest.json").write_text(json.dumps(manifest))
        (prepared/"independent-review"/"mapping.json").write_text(json.dumps(dict(cases=cases)))

        original = (prepared/"initial-input"/"B9-13.json").read_bytes()
        before = self.control.view.read_bytes()
        row = collect(self.control, records["grant"], prepared, "B9-13")
        self.assertTrue(row["opening_bound_to_native_journal"])
        self.assertEqual(row["opening_event_count"], len(opening))
        self.assertTrue(all(body not in json.dumps(row) for body in opening))
        self.assertEqual(before, self.control.view.read_bytes())

        wrong = {}
        path = prepared/"initial-input"/"B9-13.json"
        for arm in ("wrong_digest", "wrong_order", "other_grant"):
            packet = json.loads(original)
            if arm == "wrong_digest":
                path.write_bytes(original+b" ")
            elif arm == "wrong_order":
                packet["paired_events_oldest_first"].reverse()
                altered = json.dumps(packet, sort_keys=True).encode()
                path.write_bytes(altered)
                copy = [dict(item, sha256=sha256(altered).hexdigest()) if item["case"] == "B9-13" else item
                        for item in manifest]
                (prepared/"initial-manifest.json").write_text(json.dumps(copy))
            else:
                path.write_bytes(original)
                (prepared/"initial-manifest.json").write_text(json.dumps(manifest))
            try:
                collect(self.control, uuid4() if arm == "other_grant" else records["grant"], prepared, "B9-13")
            except ValueError as error:
                wrong[arm] = str(error)
        self.assertEqual(set(wrong), {"wrong_digest", "wrong_order", "other_grant"})

        row["grade"] = "pass"
        options = {"require_native_opening": True} if "require_native_opening" in signature(review).parameters else {}
        truncated = deepcopy(row)
        first = next(event for event in truncated["trace"] if event["kind"] == "input.presented")
        self.assertEqual(len(first["details"]["inputs"]), 2)
        first["details"]["inputs"].pop()
        checks = {}
        for arm, candidate in [("bound", row), ("missing_proof", dict(row, opening_bound_to_native_journal=False)),
                               ("wrong_count", dict(row, opening_event_count=1)), ("opening_omitted", truncated)]:
            assessment = review(prepared, [candidate], "candidate", **options)
            checks[arm] = dict(credited=assessment["groups"]["silent"]["passed"],
                               reasons=assessment["missing_reasons"], result=assessment["result"])
        summary = dict(events=row["opening_event_count"], misbindings=wrong, checks=checks,
                       external_requests=0, external_messages=0, formal_B9="NOT_RUN")
        with Path(os.environ["PISCES_PROVIDER_RESOURCE_TRACE"]).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(summary, sort_keys=True)+"\n")
