"""Freeze the already-elected advisory across independent provider changes."""
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path

from continuity_fixture import Provider, invoke
from deep_fixture import HTTP, chat, profile
from test_workspace import continuity

from pisces_h01.codec import Rejected
from pisces_h01.continuity.journal import parents, replay
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.self_model import KIND, elected_regulation, nominations
from pisces_h01.continuity.threads import Threads

from .provider_resource_trials import response
from .replay import ResearchFixture, config


PROTOCOL = json.loads(Path(__file__).with_name("provider-advisory-protocol.json").read_text())


class ProviderAdvisoryTrials(ResearchFixture):
    def trial(self, arm):
        flag = "no_broadcast" if arm == "no_broadcast" else "full"
        clock = PROTOCOL["clock"]
        alternate = Provider(Backend("codex", "gpt-offline-terra", "codex_ephemeral", 4,
                                     ("synthetic",), max_output=1024))
        http = HTTP([response("metered_resource"), chat("The service has completed this request.", opaque=None)])

        async def run():
            schedule = replace(config(flag)["scheduling"], self_lab=False, fresh_ms=clock["fresh_ms"])
            async with self.environment(flag, profile=profile("text", calls=8, max_output=1024),
                                        extra=(alternate,), scheduling=schedule) as (j, pinned, g, fixture):
                g.providers["deepseek"] = DeepSeek(fixture.profile, http)
                board = g.compiler.workspace
                threads = Threads(j)
                grant = g.grant.fingerprint

                async def request(thread, backend):
                    out = await g.submit(invoke(thread, preferred_backend=backend))
                    unit = j.get("unit", out.id, required=True)
                    return dict(ref=unit.ref, provider=unit.data["provider"], usable=out.usable,
                                state=unit.data["state"], accounting=unit.data["accounting"],
                                reason=unit.data["receipt"].get("reason"))

                first = await request(pinned, "deepseek")
                initial_remaining = g.ledger.remaining()
                self.clock.advance(clock["projection_delay_ms"])
                self.assertIsNotNone(g.dynamics.tick())
                cursor = j.get("cursor", g.dynamics.id, required=True)
                lane = cursor.data["self_model"]["profiles"]["deepseek"]
                await board.update()
                elected = elected_regulation(board)
                old_id, old = next(((ident, row) for ident, row in j.items("workspace").items()
                                    if row.data["content"]["kind"] == KIND), (None, None))
                chosen = j.get("cursor", "board", required=True)
                terminal_at = j.events[first["ref"]]["ingested"]
                newest = None
                if arm == "expired":
                    self.clock.advance(terminal_at + clock["fresh_ms"] + 1 - self.clock())
                elif arm == "recovered":
                    newest = await request(pinned, "deepseek")

                before_request = dict(now=self.clock(), historical_cursor=j.get("cursor", g.dynamics.id).ref,
                                      board_cursor=j.get("cursor", "board", required=True).ref,
                                      old_alive=bool(old and board.alive(old, old_id)),
                                      elected=bool(elected_regulation(board)),
                                      nominations=len(nominations(board, self.clock())))
                actual = await request(threads.open("Independent local request"), "codex")
                packet = alternate.calls[-1][0]
                data = continuity(packet.validate(alternate.profile))
                shown = [dict(ref=item["ref"], data=item["value"]["data"]) for item in data["broadcast"]
                         if item["value"]["kind"] == KIND]
                shown.extend(dict(ref=card["refs"][0], data={k: v for k, v in card["body"].items()
                                                          if k != "source_refs"})
                             for card in data.get("image_workspace", ()) if card["kind"] == "self_regulation")
                await g.control("pause")
                stopped = False
                try:
                    await request(threads.open("Request after operator pause"), "codex")
                except Rejected:
                    stopped = True
                await board.drain()
                row = dict(arm=arm, first=first, initial_remaining=initial_remaining,
                           terminal_at=terminal_at, later_success=newest,
                           h02=cursor.ref, h02_health=lane["health"], h02_health_ref=lane["health_ref"],
                           h02_parents=parents(j.events[cursor.ref], j.detail(cursor.ref)),
                           board_cursor=chosen.ref, board_until=old.data["until"] if old else None,
                           first_elected=elected.ref if elected else None, after=before_request,
                           actual=actual, broadcasts=shown,
                           pause_rejected=stopped, fixture_calls=[len(http.calls), len(alternate.calls)],
                           grant_unchanged=g.grant.fingerprint == grant, actions=len(j.items("action")),
                           migrations=len(j.items("migration")), usage=g.ledger.report()["used"],
                           external_requests=sum(len(http.calls) if key == "deepseek" else len(alternate.calls)
                                                 for key, lane in g.providers.items() if lane.external),
                           signed_replay_matches=replay(self.control).checksum() == j.checksum())
                with Path(os.environ["PISCES_PROVIDER_RESOURCE_TRACE"]).open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, sort_keys=True) + "\n")

        asyncio.run(asyncio.wait_for(run(), timeout=60))

    def test_unchanged(self):
        self.trial("unchanged")

    def test_expired(self):
        self.trial("expired")

    def test_recovered(self):
        self.trial("recovered")

    def test_no_broadcast(self):
        self.trial("no_broadcast")
