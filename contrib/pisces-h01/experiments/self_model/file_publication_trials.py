"""Exercise the existing Broker and signed readbacks with synthetic files."""
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path
from shlex import quote
from unittest.mock import patch

from continuity_fixture import Provider
from test_managed_native import bash

from pisces_h01 import events
from pisces_h01.continuity import stage
from pisces_h01.continuity.journal import parents, replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.self_model import directly_read_effect, recent_operation

from .replay import ResearchFixture, config


class FilePublicationFixture(ResearchFixture):
    def setUp(self):
        super().setUp()
        self.native.env["MONOLITH_TIERED_MEMORY"] = "0"
        self.area = self.native.work / self.control.cfg["probe_dir"]
        self.area.mkdir()
        self.target = self.area / "receipt.json"
        self.target.write_text('{"state":"before"}', encoding="utf-8")

    def save(self, result):
        target = Path(os.environ["PISCES_FILE_PUBLICATION_TRACE"])
        with target.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result, sort_keys=True)+"\n")

    def observe(self):
        self.clock.advance(3)
        with self.open() as runtime:
            ident = runtime.probe(self.target.name, "state")
            record = events.verify(self.control, runtime.store.adapter.original(runtime.db, ident))
        return dict(ref=ident, detail=record["payload"]["detail"], producer=record["producer"],
                    causal_refs=record["causal_refs"], inode=self.target.stat().st_ino,
                    branch=record["branch_id"], mode=record["mode"])

    def project(self, gate):
        self.clock.advance(5)
        self.assertIsNotNone(gate.dynamics.tick())
        journal = gate.j
        cursor = journal.get("cursor", gate.dynamics.id, required=True)
        return dict(operation=cursor.data["self_model"]["latest_operation"], ref=cursor.ref,
                    source_refs=parents(journal.events[cursor.ref], journal.detail(cursor.ref)))

    async def execute(self, gate, provider, thread, script):
        async def respond(_packet, _activity, _wire):
            return bash(script)
        provider.respond = respond
        async with Host(gate, self.native) as host:
            result = await host.step(thread)
        return result


class FilePublicationTrials(FilePublicationFixture):
    def test_publication_readbacks_and_scope(self):
        async def run():
            ready = self.area / "ready"
            path, other = (quote(str(p.relative_to(self.native.work))) for p in (self.target, ready))
            raw = '{"state":"action-value"}'
            script = (f"mkdir {other}\nprintf %s {quote(raw)} > {path}\n"
                      f"printf %s bounded > {other}/note.txt\nFINAL='Published two files.'")
            async with self.environment("full") as (journal, thread, gate, provider):
                first = self.observe()
                result = await self.execute(gate, provider, thread, script)
                ident, = result.jobs
                action = journal.get("action", ident, required=True)
                origins = dict(journal=action.ref, paths=action.data.get("published"),
                               effects=action.data["effects"], state=action.data["state"],
                               attempts=action.data["attempts"], rc=action.data["rc"])
                post = self.observe()
                self.assertEqual((ready/"note.txt").read_text(), "bounded")
                projections = [self.project(gate)]
                alternate = self.area / "operator-copy.json"
                alternate.write_text(raw, encoding="utf-8")
                alternate.replace(self.target)
                same = self.observe()
                projections.append(self.project(gate))
                self.target.write_text('{"state":"operator-value"}', encoding="utf-8")
                altered = self.observe()
                projections.append(self.project(gate))
                readback_links = [directly_read_effect(gate, ident, item["ref"])
                                  for item in (first, post, same, altered)]

                validate = getattr(stage, "verified_publication", lambda _action: None)
                terminal = action.data
                publication, = [effect for effect in terminal["effects"] if effect["operation"] == "publish"]
                shapes = dict(
                    missing=dict(terminal, published=None),
                    duplicate=dict(terminal, effects=[publication, publication]),
                    different_digest=dict(terminal, effects=[dict(publication, receipt="0"*64)]),
                    pending=dict(terminal, pending=publication),
                    partial=dict(terminal, partial=True),
                    missing_terminal=dict(terminal, state="running"),
                )
                controls = {name:validate(row) for name,row in shapes.items()}
                await gate.control("stop", "monolith")
                revoked = recent_operation(gate)
                self.assertIsNone(directly_read_effect(gate, ident, post["ref"]))
                settled = replay(self.control).checksum() == journal.checksum()
                old_epoch = journal.epoch
                used = len(provider.calls)

            async with self.environment("full") as (journal, _, gate, provider):
                generation = dict(old=old_epoch, new=journal.epoch, present=self.project(gate)["operation"],
                                  calls=len(provider.calls), replay=replay(self.control).checksum() == journal.checksum())
            self.save(dict(case="publication", root=self.control.root, action=origins, projections=projections,
                          observations=[first, post, same, altered], readback_links=readback_links,
                          shape_controls=controls, after_revocation=revoked, generation=generation,
                          signed_replay_matches=settled, local_calls=used, external_model_calls=0))

        asyncio.run(asyncio.wait_for(run(), timeout=100))

    def test_failed_worker_keeps_live_file(self):
        async def run():
            path=quote(str(self.target.relative_to(self.native.work)))
            command=f"printf %s '{{\"state\":\"discard-me\"}}' > {path}\nexit 7"
            alternate, = config("full")["extra"]
            one_call = Provider(replace(alternate.profile, limit=1))
            async with self.environment("full", calls=1, extra=(one_call,)) as (journal, thread, gate, provider):
                before = self.observe()
                await self.execute(gate, provider, thread, command)
                after = self.observe()
                action, = journal.items("action").values()
                self.save(dict(case="failed", before=before, after=after, state=action.data["state"],
                              rc=action.data["rc"], attempts=action.data["attempts"],
                              published=action.data.get("published"), projected=recent_operation(gate),
                              no_pending=not gate.ledger.pending(), signed_replay_matches=replay(self.control).checksum()==journal.checksum(),
                              local_calls=len(provider.calls), external_model_calls=0))

        asyncio.run(asyncio.wait_for(run(), timeout=90))
