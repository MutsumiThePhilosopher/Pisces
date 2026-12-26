"""Run the frozen advisory clock interventions through native provider routing."""
import asyncio
from dataclasses import replace
import json
import os
from pathlib import Path

from continuity_fixture import Provider, invoke
from deep_fixture import HTTP, chat, profile

from pisces_h01.codec import Rejected
from pisces_h01.continuity.journal import parents, replay
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.self_model import KIND, elected_regulation, lane_health, nominations
from pisces_h01.continuity.threads import Threads

from .provider_resource_trials import response
from .replay import ResearchFixture, config


PROTOCOL = json.loads(Path(__file__).with_name("provider-clock-protocol.json").read_text())


class ProviderClockTrials(ResearchFixture):
    def test_steady(self):
        self.run_arm("steady")

    def test_elapsed(self):
        self.run_arm("elapsed")

    def test_superseded(self):
        self.run_arm("superseded")

    def test_no_broadcast(self):
        self.run_arm("no_broadcast")

    def run_arm(self, arm):
        asyncio.run(asyncio.wait_for(trial(self, arm), timeout=60))


async def trial(fixture, arm):
    plan = PROTOCOL["arms"][arm]
    flag = arm if arm == "no_broadcast" else "full"
    elapsed = 0
    alternate = Provider(Backend("codex", "gpt-offline-terra", "codex_ephemeral", 4,
                                 ("synthetic",), max_output=1024))
    frames = [response("metered_resource")] + [
        chat("Settled synthetic output.", opaque=None)
        for _ in range(2 if arm == "superseded" else 1)
    ]
    http = HTTP(frames)
    schedule = replace(config(flag)["scheduling"], self_lab=False, fresh_ms=PROTOCOL["fresh_ms"])

    async with fixture.environment(flag, monotonic=lambda: elapsed / 1000,
                                   profile=profile("text", calls=8, max_output=1024),
                                   extra=(alternate,), scheduling=schedule) as (j, pinned, gate, provider):
        gate.providers["deepseek"] = DeepSeek(provider.profile, http)
        board, threads = gate.compiler.workspace, Threads(j)
        grant = gate.grant.fingerprint

        async def call(thread, preferred=None):
            result = await gate.submit(invoke(thread, preferred_backend=preferred))
            unit = j.get("unit", result.id, required=True)
            event = j.events[unit.ref]
            return dict(ref=unit.ref, kind=event["kind"], seq=event["seq"], wall=event["ingested"],
                        elapsed=event["elapsed_ms"], provider=unit.data["provider"],
                        state=unit.data["state"], accounting=unit.data["accounting"],
                        reason=unit.data["receipt"].get("reason"), usable=result.usable)

        first = await call(pinned, "deepseek")
        elapsed += PROTOCOL["election_delay_ms"]
        fixture.clock.advance(PROTOCOL["election_delay_ms"])
        gate.dynamics.tick()
        cursor = j.get("cursor", gate.dynamics.id, required=True)
        await board.update()
        board_cursor = j.get("cursor", "board", required=True).ref
        elected = elected_regulation(board)
        old_id, old = next(((ident, row) for ident, row in j.items("workspace").items()
                            if row.data["content"]["kind"] == KIND), (None, None))

        elapsed += plan["elapsed_step"]
        fixture.clock.advance(plan["wall_step"])
        superseding = None
        if arm == "superseded":
            superseding = await call(pinned, "deepseek")
            fixture.clock.advance(plan["wall_correction"])
        observed = dict(wall=fixture.clock(), elapsed=int((j.monotonic() - j.zero) * 1000),
                        lane=lane_health(gate, provider.profile, gate.ledger.current().values()),
                        live=bool(old and board.alive(old, old_id)), elected=bool(elected_regulation(board)),
                        nominations=len(nominations(board, fixture.clock())),
                        h02=j.get("cursor", gate.dynamics.id).ref,
                        h03=j.get("cursor", "board", required=True).ref)
        before_call = gate.ledger.remaining()
        fresh = await call(threads.open("Independent task after clock observation"))
        after_call = gate.ledger.remaining()
        routed = [parents(j.events[ref], j.detail(ref)) for ref in j.order
                  if j.detail(ref)["facts"].get("self_regulation") == "prefer_fresh_lane"]
        await gate.control("pause")
        stopped = False
        try:
            await call(threads.open("Task after pause"))
        except Rejected:
            stopped = True
        await board.drain()
        lane = cursor.data["self_model"]["profiles"]["deepseek"]
        row = dict(arm=arm, first=first, superseding=superseding, observed=observed, fresh=fresh,
                   health=[lane["health"], lane["health_ref"]], h02=cursor.ref, h03=board_cursor,
                   h02_parents=parents(j.events[cursor.ref], j.detail(cursor.ref)),
                   initial_elected=elected.ref if elected else None,
                   board_validity={key: old.data[key] for key in ("at", "until", "expiry")} if old else None,
                   routed=routed, calls=[len(http.calls), len(alternate.calls)],
                   permits=[before_call, after_call, gate.ledger.remaining()], stopped=stopped,
                   grant_unchanged=grant == gate.grant.fingerprint, actions=len(j.items("action")),
                   migrations=len(j.items("migration")),
                   external=sum(count for count, adapter in [(len(http.calls), gate.providers["deepseek"]),
                                                              (len(alternate.calls), alternate)] if adapter.external),
                   replay_matches=replay(fixture.control).checksum() == j.checksum())
        with Path(os.environ["PISCES_PROVIDER_RESOURCE_TRACE"]).open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
