"""Longitudinal recall, through real native shellm and the protected job capability."""
import json
import os
from pathlib import Path

from continuity_fixture import AsyncCase
from pisces_h01.codec import canonical, hashed, Rejected
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity import feedback
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.recall import experiences
from pisces_h01.continuity.threads import Threads
from test_managed_native import bash
import test_managed_direct as base


class Pages(AsyncCase):
    setUp=base.Direct.setUp
    post=base.Direct.post
    count=base.Direct.count

    def test_C11_M05_history_across_old_versions_and_paired_pages(self):
        earlier=base.nonce(7)
        last=base.nonce(8)
        large=dict(draft="日光"*1000,arguments=["sky "*300]*14,position=last)
        async def scenario(j,t,g,p):
            chain=Threads(j)
            other=chain.open("Past interest",delta=dict(note=earlier))
            for i in range(7):
                chain.revise(other,i+1,dict(note="changed "+str(i)))
            chain.revise(other,8,large)
            grant=g.grant
            profile=grant.backends["codex"]
            async with Host(g,self.native) as host:
                dm=Paired(host,self.store,self.start)
                await dm.poll()
                from sandbox.period_echo import verified_pair
                with self.store.locked():
                    binding=verified_pair(self.store,j.instance,self.store.verify()["binding"])
                g.compiler.pair_digest=binding
                self.assertTrue(binding)
                old=j.checksum()
                for bad in (dict(before=-5),dict(path="/etc"),dict(offset=True)):
                    with self.assertRaises(Rejected):
                        experiences(j,grant,profile,binding,bad)
                pages=[]
                fragments=[]
                page={}
                for _ in range(30):
                    out,refs=experiences(j,grant,profile,binding,page)
                    self.assertTrue(all(k in j.events for k in refs))
                    self.assertLess(len(canonical(out).encode()),20480)
                    if "fragment" in out:
                        self.assertEqual(out["offset"],len("".join(fragments)))
                        fragments.append(out["fragment"])
                        digest=out["record_hash"]
                    pages.extend(out["revisions"])
                    page=out.get("next")
                    if not page:
                        break
                self.assertIsNone(page)
                self.assertGreater(len(fragments),1)
                whole=json.loads("".join(fragments))
                self.assertEqual(hashed(whole),digest)
                self.assertEqual(whole["material"]["position"],last)
                revs=[r for r in pages if r["thread"]==other]
                self.assertEqual([r["version"] for r in revs],list(range(8,0,-1)))
                self.assertEqual(revs[-1]["material"]["note"],earlier)
                self.assertEqual(j.checksum(),old)

                pairs=[(base.nonce(5),base.nonce(6)) for _ in range(4)]
                iterations=0
                count=0
                def words(k):
                    q,a=pairs[k]
                    return "Still thinking of "+q+" and "+a+"."
                async def answer(pkt,activity,prompt):
                    nonlocal iterations,count
                    body=pkt.raw.decode()
                    if pkt.envelope["role"]=="notes":
                        return "Nothing to add."
                    if pkt.envelope["role"]=="responder":
                        index=count
                        count+=1
                        return words(index)
                    iterations+=1
                    if iterations==1:
                        return bash("continuity conversation")
                    if iterations==2:
                        self.assertIn(pairs[-1][1],body)
                        self.assertNotIn(pairs[0][1],body)
                        return bash("printf '%s' '"+canonical(cursor)+"' | continuity conversation")
                    if iterations==3:
                        self.assertIn(pairs[0][1],body)
                        return bash("printf '%s' '"+canonical(dict(before=j.events[revs[-1]['step']]['seq']+1))+
                                    "' | continuity experience")
                    self.assertIn(earlier,body)
                    return bash("printf '%s' '"+earlier+"' > finding\nFINAL='Revisited.'")
                p.respond=answer
                for question,a in pairs:
                    self.post("Return to "+question+"?")
                    await dm.poll()
                    await dm.respond()
                self.assertEqual(self.count(),4)
                h,refs=feedback.recall(j,grant,binding)
                self.assertEqual(len(h["exchanges"]),3)
                cursor=h["next"]
                second,older=feedback.recall(j,grant,binding,cursor)
                self.assertEqual(second["exchanges"][0]["parts"][0]["text"],words(0))
                self.assertFalse(set(refs)&set(older))
                self.assertNotIn("next",second)
                self.assertFalse(feedback.recall(j,grant,hashed("another"),cursor)[0]["exchanges"])
                result=await host.step(t)
                self.assertEqual(result.finish,"local_final",result)
                self.assertEqual((self.native.work/"finding").read_text(),earlier)
                self.assertEqual(self.count(),4)
                if os.getenv("H01_EVIDENCE"):
                    (Path(os.environ["H01_EVIDENCE"])/"long-recall.json").write_text(canonical(
                        dict(revisions=len(revs)+1,verified_fragments=len(fragments),thread_oldest=True,
                             paired_pages=2,simulated_exchanges=4,new_posts=0,action_changed=True)))
        self.drive(scenario,calls=22,paired_dm=True,options=dict(workspace=True),tool_seconds=20)
