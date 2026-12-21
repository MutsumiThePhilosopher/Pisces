"""Competition under backlog. Real signed board, scheduler, and fixture provider."""

import asyncio
from types import SimpleNamespace
from unittest.mock import patch

from continuity_fixture import AsyncCase, message
from test_multi_reflections import two

from pisces_h01.codec import Rejected
from pisces_h01.continuity.cognitiond import Cognition
from pisces_h01.continuity.journal import change, replay, uuid4
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads


class Rotation(AsyncCase):
    def backlog(self, enabled, *, priority=False, due=False, no_space=False):
        async def run(j, t, g, p):
            _, _, other = two(j, t)
            ordinary = [Threads(j).open(f"Existing item {i}") for i in range(21)]
            picks = []

            async def step(tid):
                picks.append(tid)
                ident = uuid4()
                j.emit(
                    "runtime.clock",
                    [
                        change(
                            "service",
                            ident,
                            None,
                            {"owner": j.epoch, "thread": tid, "state": "closed"},
                        )
                    ],
                    [j.get("thread", tid).ref],
                )
                return SimpleNamespace(id=ident, finish="local_final", units=[])

            host = SimpleNamespace(g=g, wake=asyncio.Event(), authorize=None, step=step)
            cog = Cognition(host)
            for n in range(4):
                if n == 3:
                    if priority:
                        await g.inbox.receive(
                            message(ordinary[0], 2, "A new user observation")
                        )
                    if due:
                        cog.arbiter.gap[ordinary[0]] = g.cfg.ready_gap
                cap = 0 if no_space else 3
                with patch.object(
                    cog.board, "_collect", return_value=([], "normal", cap, 8192, [], 0)
                ):
                    await cog.board.update()
                await cog.opportunity()
                self.assertIsNotNone(cog.foreground)
                await cog.foreground
                await cog.finish()
            self.assertEqual(len(picks), 4)
            self.assertFalse(set(picks[:3]) - {*ordinary})
            if enabled and not priority and not due and not no_space:
                self.assertIn(picks[-1], {t, other})
                self.assertEqual(
                    (cog.revisits, cog.opened, cog.board.nominees), (1, 0, 2)
                )
                self.assertEqual(
                    j.get("thread", other if picks[-1] == t else t).data["state"],
                    "dormant",
                )
                self.assertEqual(
                    j.get("runtime", g.grant.id).data["opportunity"], "reflection"
                )
            else:
                self.assertNotIn(picks[-1], {t, other})
                if due:
                    self.assertEqual(picks[-1], ordinary[0])
            self.assertFalse(p.calls)
            self.assertEqual(replay(self.control).checksum(), j.checksum())

        self.drive(
            run,
            rounds=5,
            rest_ms=0,
            calls=9,
            scheduling=Scheduling(image_cognition=True),
            options={"workspace": True, "local_read_trials": enabled},
        )

    def test_baseline_backlog_blocks_both(self):
        self.backlog(False)

    def test_real_board_selects_amid_21_existing_threads(self):
        self.backlog(True)

    def test_fresh_input_blocks_the_extra_opportunity(self):
        self.backlog(True, priority=True)

    def test_waiting_turn_precedes_background(self):
        self.backlog(True, due=True)

    def test_no_board_capacity_no_activation(self):
        self.backlog(True, no_space=True)

    def test_research_observer_cannot_be_attached_to_dm(self):
        async def run(*_):
            self.fail("research mode should not admit a paired identity")

        with self.assertRaisesRegex(Rejected, "reflection_scope"):
            self.drive(
                run,
                paired_dm=True,
                scheduling=Scheduling(image_cognition=True),
                options={"workspace": True, "multi_reflections": True},
            )
