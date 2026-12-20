"""Change the observation while a real DeepSeek tool is between checks."""
import secrets

from continuity_fixture import AsyncCase,message
from deep_fixture import HTTP,call,chat,profile
from pisces_h01.codec import canonical
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek
from test_managed_native import bash


class CrossedTool(AsyncCase):
    def exercise(self,phase,prefix=False,kind="sandbox_job"):
        fact="specimen."+secrets.token_hex(6)
        revision=secrets.token_hex(11)
        out=call(kind,"printf discarded > obsolete" if kind=="sandbox_job" else "index")
        tail=call("sandbox_job","printf forbidden > after")
        first=call("sandbox_job","printf retained >> before")
        batch=([first] if prefix else [])+[out]+([tail] if phase!="accepted" else [])
        async def run(j,t,g,p):
            link=HTTP([chat(tools=batch),chat(bash("printf valid > resumed\nFINAL='Revised.'"))])
            g.providers["deepseek"]=DeepSeek(p.profile,link)
            async with Host(g,self.native) as h:
                record=h.broker.record
                hits=[]
                async def race(ident,state,**kw):
                    result=await record(ident,state,**kw)
                    current=j.get("action",ident,required=True).data
                    if state==phase and current["call"]==out["id"]:
                        hits.append(ident)
                        await g.inbox.receive(message(t,"crossed",revision,affects=(fact,)))
                    return result
                h.broker.record=race
                a=await h.step(t,dependencies=(fact,))
                self.assertEqual(len(hits),1)
                self.assertEqual((a.finish,a.code,a.errors),("stale",0,[]),a)
                self.assertFalse(g.draining or g.ledger.pending())
                self.assertEqual(len(link.calls),1)
                action=j.get("action",hits[0]).data
                self.assertIn(action["state"],("cancelled","rejected"))
                self.assertFalse(action.get("pending") or action.get("effects"))
                if phase=="accepted" and kind=="sandbox_job":
                    self.assertEqual((action["attempts"],action["reason"]),(0,"action_stale"))
                self.assertEqual(len(j.items("action")),int(prefix)+1)
                if prefix:
                    self.assertEqual((self.native.work/"before").read_text(),"retained")
                    rows=self.native.rows("shell-output")
                    self.assertTrue(any(r.get("type")=="shell-output" and r.get("exit")==0
                                        and r.get("request_ref")==a.units[0] for r in rows))
                b=await h.step(t,dependencies=(fact,))
                self.assertEqual((b.finish,b.code,b.errors),("local_final",0,[]),b)
                self.assertEqual(len(link.calls),2)
                self.assertIn(revision,canonical(link.calls[-1]))
                self.assertNotIn(out["id"],canonical(link.calls[-1]))
                self.assertTrue(all(m["role"]!="tool" for m in link.calls[-1]["messages"]))
                self.assertTrue((self.native.work/"resumed").is_file())
                self.assertFalse((self.native.work/"obsolete").exists())
                self.assertFalse((self.native.work/"after").exists())
        self.drive(run,profile=profile())

    def test_after_accept_before_spawn(self):
        self.exercise("accepted")

    def test_before_accept_keeps_verified_prefix_only(self):
        self.exercise("proposed",prefix=True)

    def test_during_worker_discards_stage(self):
        self.exercise("running")

    def test_read_cancelled_before_open(self):
        self.exercise("accepted",kind="memory_read")
