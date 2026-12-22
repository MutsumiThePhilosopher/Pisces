"""Focused independent cold preview renewal, source withdrawal, no effects."""
import asyncio
from unittest.mock import patch
from continuity_fixture import AsyncCase
from test_multi_reflections import settings,two
from pisces_h01.codec import key
from pisces_h01.continuity.journal import Journal
from pisces_h01.continuity.threads import Threads

class ColdPreview(AsyncCase):
    def test_current_preview_new_epoch_not_duplicate_or_old_authority(self):
        async def run():
            cfg=settings();cfg.update(duration=600000)
            async with self.env(**cfg) as (j,t,g,p):
                _,_,other=two(j,t)
                board=g.compiler.workspace
                with patch.object(board,"_collect",return_value=([],"normal",8,8000,[],0)):
                    await board.update()
                    ids={key("common-native","common_reflection",x) for x in (t,other)}
                    rows={x:j.get("workspace",x).ref for x in ids}
                    self.assertTrue(ids<=set(j.get("cursor","board").data["selected"]))
                    self.assertFalse(p.calls)
                    epoch=j.epoch
            async with self.env(journal=Journal(self.control),**cfg) as (j,_,g,p):
                self.assertGreater(j.epoch,epoch)
                board=g.compiler.workspace
                with patch.object(board,"_collect",return_value=([],"normal",8,8000,[],0)):
                    await board.update()
                    self.assertTrue(ids<=set(j.get("cursor","board").data["selected"]))
                    self.assertTrue(all(j.get("workspace",x).ref!=rows[x] for x in ids))
                    self.assertTrue(all(j.get("workspace",x).data["epoch"]==j.epoch for x in ids))
                    ts=Threads(j);ts.transition(t,ts.get(t)[0].version,"archived","withdrawn")
                    await board.update()
                    self.assertNotIn(key("common-native","common_reflection",t),j.get("cursor","board").data["selected"])
                    self.assertFalse(p.calls)
        asyncio.run(asyncio.wait_for(run(),timeout=90))
