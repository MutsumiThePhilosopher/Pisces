"""A cue may leave the board before its immutable source leaves the provider history."""
from support import Clock
from continuity_fixture import AsyncCase, invoke
from deep_fixture import HTTP, chat, profile
import test_managed_direct
from pisces_h01 import library
from pisces_h01.codec import canonical, millis
from pisces_h01.continuity.journal import Journal
from pisces_h01.continuity.policy import window
from pisces_h01.continuity.providers.deep_history import world_bindings, world_live
from pisces_h01.continuity.providers.deepseek import DeepSeek
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.runtime import session


class ShelfPrefix(AsyncCase):
    setUp = test_managed_direct.Direct.setUp

    def test_expired_listing_no_longer_competes_but_exact_prior_context_survives(self):
        shelf = self.native.id / "library"
        (shelf / "draft.md").rename(self.home / "first-draft")
        draft = "A synthetic gauge log."
        with session(self.control) as r:
            r.drain()
            library.offer(r, draft, [], 1)
            r.drain()
            library.offer(r, None, [], 2)
        clock = Clock()
        clock.t = millis()
        journal = Journal(self.control, clock=clock, monotonic=lambda: clock()/1000)
        p = window(profile(calls=5, buffer_seconds=450))
        cfg = Scheduling(image_cognition=True).window()

        async def run(j, tid, g, _):
            http = HTTP([chat("Read."), chat("Continue."), chat("Recheck.")])
            g.providers["deepseek"] = DeepSeek(p, http)
            iv = invoke(tid, body="Consider the reading.")
            out = await g.submit(iv)
            self.assertTrue(out.usable)
            unit = j.get("unit", out.id).data
            manifest = unit["manifest"]
            links = world_bindings(manifest)
            def kind(i):
                return j.get("workspace", i).data["content"]["kind"]
            ident, = [i for i in links if kind(i) == "library"]
            stamp = j.get("workspace", ident).data["listing"]
            self.assertNotIn(stamp, canonical(manifest))
            self.assertNotIn(stamp, canonical(http.calls))
            self.assertNotIn(draft.strip(), canonical(http.calls))
            self.assertTrue(world_live(g, links, unit))
            clock.advance(cfg.broadcast_ms + 1)
            board = g.compiler.workspace
            self.assertFalse(board.alive(j.get("workspace", ident), ident))
            self.assertFalse(world_live(g, links, unit))
            self.assertTrue(world_live(g, links, unit, retained=True))
            for other in (None, dict(unit, role="responder"), dict(unit, epoch=j.epoch+1),
                          dict(unit, grant="another")):
                self.assertFalse(world_live(g, links, other, retained=True))
            self.assertFalse(world_live(g, {ident: "wrong"}, unit, retained=True))
            # A missing latest offer exposes an older offer with identical
            # draft bytes. An identical draft alone is not its provenance.
            offer = shelf / "2.json"
            away = self.home / "missing-offer"
            offer.rename(away)
            try:
                self.assertFalse(world_live(g, links, unit, retained=True))
            finally:
                away.rename(offer)
            self.assertTrue(world_live(g, links, unit, retained=True))
            second = await g.submit(iv)
            self.assertTrue(second.usable)
            actual = second.receipt.wire()["protocol"]
            self.assertEqual(actual["input_kind"], "delta", actual["rollover"])
            self.assertGreater(actual["prefix"]["reused_messages"], 0)
            self.assertNotIn(ident, world_bindings(j.get("unit", second.id).data["manifest"]))
            self.assertFalse(any(i == ident for i, _ in board.visible(tid, p, current=True)))
            # Same size and page count. A timestamp or title alone never suffices.
            (shelf / "draft.md").write_text(draft.replace("gauge", "tidal"))
            self.assertFalse(world_live(g, links, unit, retained=True))
            third = await g.submit(iv)
            self.assertTrue(third.usable)
            again = third.receipt.wire()["protocol"]
            self.assertEqual(again["input_kind"], "cold")
            self.assertEqual(again["rollover"], "world_source_revised")
            self.assertNotIn("Read.", canonical(http.calls[-1]))
            self.assertFalse(g.ledger.pending() or j.items("action"))
        self.drive(run, journal=journal, profile=p, calls=5, receive=10000,
                   scheduling=cfg, options=dict(workspace=True))
