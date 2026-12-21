"""Native Flash receipt of a real, denied staging transaction, then a corrected action."""
import json
import os
from pathlib import Path
import secrets

from continuity_fixture import AsyncCase
from deep_fixture import HTTP,call,chat,profile
from pisces_h01.codec import Rejected,hashed
from pisces_h01.continuity.actions import _denial_matches, verified_denial
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.providers.deepseek import DeepSeek,verified_results
from test_managed_native import bash


class Denied(AsyncCase):
    def test_M01_M06_M13_D02_protected_name_returns_sealed_denial_then_safe_write(self):
        hidden=".file-"+secrets.token_hex(4)
        visible="report-"+secrets.token_hex(5)
        private="stage-only-"+secrets.token_hex(6)
        # Both files exist only in the disposable staging tree.
        bad=call("sandbox_job","printf candidate > "+visible+"; printf local > "+hidden+
                  "; printf %s '"+private+"'",tag="block")
        chosen=secrets.token_hex(7)
        first={}
        def serve(calls):
            if len(calls)==1:
                return chat(tools=[bad])
            current=calls[-1]["messages"]
            receipt=current[-2]
            self.assertEqual(receipt["role"],"tool")
            data=json.loads(receipt["content"])
            if len(calls)==2:
                self.assertEqual(receipt["tool_call_id"],bad["id"])
                self.assertEqual(data["rc"],125)
                self.assertEqual(data["stdout"],"")
                self.assertIsNone(data["final"])
                self.assertIn("protected_name",data["stderr"])
                self.assertNotIn(private,receipt["content"])
                self.assertNotIn(hidden,receipt["content"])
                self.assertFalse((self.native.work/hidden).exists())
                self.assertFalse((self.native.work/visible).exists())
                first.update(data)
                return chat(tools=[call("sandbox_job","printf %s "+chosen+" > "+visible)])
            self.assertEqual(data["rc"],0)
            return chat(bash("FINAL='The replacement is present.'"))
        async def scenario(j,t,g,p):
            link=HTTP(serve)
            g.providers["deepseek"]=DeepSeek(p.profile,link)
            async with Host(g,self.native) as h:
                result=await h.step(t)
                if link.failure:
                    raise link.failure
                self.assertEqual((result.finish,result.code,result.errors),("local_final",0,[]),result)
                self.assertEqual(len(link.calls),3)
                self.assertFalse(g.draining or g.ledger.pending() or h.broker.running)
                self.assertEqual((self.native.work/visible).read_text(),chosen)
                self.assertFalse((self.native.work/hidden).exists())
                actions=[j.get("action",i).data for i in result.jobs]
                self.assertEqual(len(actions),3)
                denied,corrected=actions[:2]
                self.assertEqual((denied["state"],denied["rc"],denied["reason"]),
                                 ("cancelled",0,"protected_name"))
                self.assertFalse(denied["effects"] or denied["pending"])
                self.assertNotEqual(denied["result"],hashed(first))
                self.assertEqual(denied["denial"]["hash"],hashed(first))
                self.assertTrue(verified_denial(denied,first))
                self.assertEqual(denied["call"],"block")
                self.assertFalse(_denial_matches(dict(denied,call=None),first))
                self.assertFalse(verified_denial(dict(denied,call="other"),first))
                for fields in (dict(id=corrected["id"]),dict(capability="memory_read"),
                               dict(call=None),dict(started=None),dict(state="unknown"),dict(rc=1),
                               dict(reason="job_interrupted"),dict(pending={"effect":1}),dict(attempts=2),
                               dict(effects=corrected["effects"]),dict(partial=True),dict(published=[1]),
                               dict(denial=None),dict(result=hashed("tampered"))):
                    with self.subTest(changed=list(fields)):
                        self.assertFalse(verified_denial(dict(denied,**fields),first))
                self.assertEqual(corrected["state"],"finished")
                self.assertEqual(len(corrected["effects"]),1)
                self.assertIn("publish",{x["operation"] for x in corrected["effects"]})
                u=j.get("unit",result.units[0]).data
                with self.assertRaisesRegex(Rejected,"unverified_tool"):
                    verified_results(g,u,p.profile,["synthetic"],[(denied["id"],dict(first,rc=0))])
                with self.assertRaisesRegex(Rejected,"feedback_authority"):
                    verified_results(g,dict(u,epoch=u["epoch"]+1),p.profile,["synthetic"],[(denied["id"],first)])
                self.assertEqual(g.ledger.report()["providers"]["deepseek"]["units"],3)
                self.assertEqual(replay(self.control).checksum(),j.checksum())
                if os.environ.get("H01_EVIDENCE"):
                    out=dict(simulated_provider=True,network=False,terminal=result.finish,
                        real_sandbox=True,worker_rc=denied["rc"],receipt_rc=first["rc"],
                        reason=denied["reason"],blocked_effects=len(denied["effects"]),
                        calls=len(link.calls),replay_matches=True,real_write=hashed(chosen),
                        observed=hashed((self.native.work/visible).read_text()),
                        manual_retry=False,unknown=0)
                    (Path(os.environ["H01_EVIDENCE"])/"tool-denial.json").write_text(
                        json.dumps(out,indent=2,sort_keys=True)+"\n")
        self.drive(scenario,profile=profile())

    def test_D02_M06_deletion_and_hidden_path_do_not_leak_partial_results(self):
        name="entry-"+secrets.token_hex(4)
        calls=[call("sandbox_job","rm "+name+"; printf kept-in-stage > other"),
               call("sandbox_job","mkdir .scratch; printf changed > "+name),
               call("sandbox_job","cat "+name)]
        def serve(packets):
            i=len(packets)-1
            if i:
                row=packets[-1]["messages"][-2]
                self.assertEqual(row["tool_call_id"],calls[i-1]["id"])
                data=json.loads(row["content"])
                if i<3:
                    self.assertEqual(data["rc"],125)
                    self.assertIn(("deletion_denied","protected_name")[i-1],data["stderr"])
                else:
                    self.assertEqual(data["rc"],0)
                    self.assertIn("preserved",data["stdout"])
                self.assertEqual((self.native.work/name).read_text(),"preserved")
                self.assertFalse((self.native.work/"other").exists())
                self.assertFalse((self.native.work/".scratch").exists())
            return chat(tools=[calls[i]]) if i<3 else chat(bash("FINAL='No change.'"))
        async def scenario(j,t,g,p):
            (self.native.work/name).write_text("preserved")
            link=HTTP(serve)
            g.providers["deepseek"]=DeepSeek(p.profile,link)
            async with Host(g,self.native) as h:
                result=await h.step(t)
                if link.failure:
                    raise link.failure
                self.assertEqual((result.finish,result.code,result.errors),("local_final",0,[]),result)
                self.assertEqual(len(link.calls),4)
                self.assertEqual([j.get("action",i).data["state"] for i in result.jobs],
                                 ["cancelled","cancelled","finished","finished"])
                self.assertEqual(replay(self.control).checksum(),j.checksum())
        self.drive(scenario,profile=profile())
