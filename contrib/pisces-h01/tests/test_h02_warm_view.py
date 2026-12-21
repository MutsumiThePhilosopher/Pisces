"""Actual DeepSeek local HTTP encoding, zero external calls; H02 lineage."""
from dataclasses import replace
from unittest.mock import patch
from test_grounded_motivation_research import EvidenceMotivation
from test_multi_reflections import two
from continuity_fixture import Provider,invoke
from deep_fixture import HTTP,chat,profile
from pisces_h01.codec import canonical,key
from pisces_h01.continuity.threads import Threads
from pisces_h01.continuity.providers.deepseek import DeepSeek

class H02WarmView(EvidenceMotivation):
    def test_warm_numeric_state_then_revoked_feedback_cold(self):
        async def run(j,t,g,p):
            ts=Threads(j);board=g.compiler.workspace
            _,_,other=two(j,t)
            def digest(tid,n):return canonical(dict(target=key("image-idle-wander",tid),value_digest=n*64))
            a=await self.observe(j,g,t,"synthetic.h02-check","before.a",digest(t,"0"))
            b=await self.observe(j,g,other,"synthetic.h02-check","before.b",digest(other,"0"))
            g.dynamics.tick()
            with patch.object(board,"_collect",return_value=([],"normal",8,8000,[],0)):
                await board.update()
                target=g.image_cognition.idle()
                before=a if target==t else b
                sid,acquired=self.open_service(j,target)
                self.assertTrue((await g.submit(invoke(target,preferred_backend="deepseek"))).usable)
                row,_,_=g.image_cognition._idle_state()
                after=await self.observe(j,g,target,"synthetic.h02-check","after.lineage",digest(target,"0"),
                                         (row.ref,before,acquired))
                g.image_cognition.settle_idle(target,self.close(j,target,sid),interrupted=False,
                                   modified=False,completed=True,check_refs=(before,after))
                ts.transition(target,ts.get(target)[0].version,"dormant","quiet")
                self.clock.advance(122000)
                g.dynamics.tick()
                ts.transition(target,ts.get(target)[0].version,"runnable","trusted test continuation")
                # Same native thread and segment; input remains valid. Only
                # H02 numeric time changes, then source is corrected.
                http=HTTP([chat("first-h02-view"),chat("second-h02-view"),chat("cold-h02-view")])
                adapter=DeepSeek(g.providers["deepseek"].profile,http)
                g.providers["deepseek"]=adapter
                inv=invoke(target,preferred_backend="deepseek")
                out=await g.submit(inv);self.assertTrue(out.usable)
                first=j.get("unit",out.id).data["manifest"]
                first_part=next(x for x in first["included"] if x["kind"]=="h02_state")
                self.clock.advance(1000);g.dynamics.tick()
                out=await g.submit(inv);self.assertTrue(out.usable)
                second=j.get("unit",out.id).data["manifest"]
                second_part=next(x for x in second["included"] if x["kind"]=="h02_state")
                self.assertNotEqual(first_part["refs"],second_part["refs"])
                self.assertEqual(first_part["lineage"],second_part["lineage"])
                self.assertIn("first-h02-view",canonical(http.calls[1]))
                # No new tick: present must refuse old source immediately,
                # existing warm transcript must retire before actual egress.
                await self.observe(j,g,target,"synthetic.h02-check","after.lineage",digest(target,"1"),
                                         (row.ref,before,acquired),revision=2,phase="edited")
                out=await g.submit(inv);self.assertTrue(out.usable)
                third=j.get("unit",out.id).data["manifest"]
                self.assertFalse(any(x["kind"]=="h02_state" for x in third["included"]))
                self.assertNotIn("first-h02-view",canonical(http.calls[2]))
                self.assertNotIn("second-h02-view",canonical(http.calls[2]))
                self.assertEqual(len(http.calls),3)
        cfg=self.options()
        cfg["extra"]=(Provider(profile(mode="text",calls=8,max_output=1024)),)
        cfg["scheduling"]=replace(cfg["scheduling"],h02_dynamics=True)
        self.drive(run,**cfg)

    def test_persistent_codex_numeric_warm_then_workset_revision_cold(self):
        from test_app_session import Local
        from pisces_h01.continuity.providers.codex_session import Codex
        from pisces_h01.continuity.policy import Backend
        async def run(j,t,g,p):
            ts=Threads(j)
            g.dynamics.tick()
            local=Local(self.home)
            codex=g.providers["codex"]=Codex(p.profile,local)
            inv=invoke(t,preferred_backend="codex")
            one=await g.submit(inv);self.assertTrue(one.usable)
            self.clock.advance(1000);g.dynamics.tick()
            two=await g.submit(inv);self.assertTrue(two.usable)
            a=next(x for x in j.get("unit",one.id).data["manifest"]["included"] if x["kind"]=="h02_state")
            b=next(x for x in j.get("unit",two.id).data["manifest"]["included"] if x["kind"]=="h02_state")
            self.assertNotEqual(a["refs"],b["refs"]);self.assertEqual(a["lineage"],b["lineage"])
            self.assertEqual(len(local.calls("thread/start")),1)
            ts.revise(t,ts.get(t)[0].version,dict(note="new explicit revision"))
            g.dynamics.tick()
            three=await g.submit(inv);self.assertTrue(three.usable)
            c=next(x for x in j.get("unit",three.id).data["manifest"]["included"] if x["kind"]=="h02_state")
            self.assertNotEqual(c["lineage"],b["lineage"])
            self.assertEqual(len(local.calls("thread/start")),2)
            self.assertEqual(codex.resets[-1]["cause"],"scope_changed")
            self.assertEqual(len(local.calls("turn/start")),3)
        cfg=self.options()
        cfg["profile"]=Backend("codex","gpt-offline-terra","codex_session",14,("synthetic",),
                                  max_output=1024,checkpoint_seconds=300)
        cfg["scheduling"]=replace(cfg["scheduling"],h02_dynamics=True)
        self.drive(run,**cfg)
