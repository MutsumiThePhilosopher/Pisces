"""A local lexical link has no usable address or communication permission."""
import json
import os
from pathlib import Path
import secrets

from continuity_fixture import AsyncCase, invoke
from pisces_h01 import library
from pisces_h01.codec import canonical, hashed, Rejected
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.runtime import session
import test_managed_direct as direct
from test_managed_native import bash
from test_workspace import continuity


class Reminders(AsyncCase):
    setUp=direct.Direct.setUp
    post=direct.Direct.post
    count=direct.Direct.count

    def gap(self,needle):
        n=self.native
        for i in range(22):
            n.append("thought",source="monolith",content="A repeated investigation "+str(i))
        n.append("thought",source="monolith",content="Another perspective on "+needle)
        return n.rows("thought")[-1]["step_id"]

    def test_C16_M12_generated_pointer_is_not_a_card_but_text_still_is(self):
        from pisces_h01 import attention
        from pisces_h01.continuity.workspace import optional,sensitive_card
        sid="abcdabcd-1234-4321-8987-aabbccddeeff"
        tid="abcdabcd-3344-4433-8255-aabbccddeeff"
        def link(**extra):
            data=dict(origin="conversation",local="traj show "+sid,**extra)
            item=optional("association",data,[sid,tid],1000,.35)
            return dict(kind=item["kind"],data=data,refs=item["refs"],target=item["target"],changed=1000)
        item=link()
        self.assertTrue(attention.CARD.search(canonical(item)))
        self.assertFalse(sensitive_card(item))
        self.assertEqual(item["data"]["local"],"traj show "+sid)
        self.assertTrue(sensitive_card(link(basis="1234-4321-8987")))
        self.assertTrue(sensitive_card(dict(item,kind="recent")))
        with self.assertRaises(Rejected):
            sensitive_card(dict(item,refs=[tid,sid]))
        with self.assertRaises(Rejected):
            sensitive_card(dict(item,data=dict(item["data"],local="traj show "+sid+" other")))

    def test_C16_M12_cross_experience_changes_next_native_lookup(self):
        needle="motif"+secrets.token_hex(5)
        hidden="unprinted"+secrets.token_hex(5)
        async def run(j,t,g,p):
            lookup=self.native.work/"retrieved"
            async def respond(pkt,a,q):
                if pkt.envelope["role"]=="responder":
                    return "NO_REPLY"
                if pkt.envelope["role"]=="recap":
                    return canonical(dict(summary="Earlier passages",themes=[],step_ids=[]))
                view=continuity(q)
                rows=[x for x in view["broadcast"] if x["value"]["kind"]=="association"]
                self.assertEqual(len(rows),1)
                value=rows[0]["value"]
                self.assertEqual(value["data"]["origin"],"conversation")
                self.assertEqual(value["refs"],[source,trigger])
                self.assertNotIn(hidden,canonical(view["broadcast"]))
                self.assertNotIn(needle,canonical(value))
                self.assertNotIn("communication",view)
                return bash(value["data"]["local"]+" --field content > retrieved\nFINAL='revisited'")
            p.respond=respond
            async with Host(g,self.native) as h:
                dm=Paired(h,self.store,self.start)
                original="A distant "+needle+" "+hidden
                ident=self.post(original)
                await dm.poll()
                await dm.respond()
                self.assertEqual(j.get("reply",ident).data["state"],"no_reply")
                source=j.get("reply",ident).data["incoming"]
                # Repeated but unrelated foreground and a forged message are insufficient.
                self.native.append("message",source="chat",content=needle,**{"from":"invented","to":"pisces"})
                trigger=self.gap("different")
                w=g.compiler.workspace
                await w.update()
                self.assertFalse(any(x.data["content"]["kind"]=="association" for x in j.items("workspace").values()))
                self.native.append("thought",source="monolith",content="Another perspective on "+needle)
                trigger=self.native.rows("thought")[-1]["step_id"]
                finished=await h.step(t)
                self.assertEqual(finished.finish,"local_final",finished)
                self.assertEqual(lookup.read_text().strip(),original)
                self.assertEqual(self.count(),0)
                self.assertFalse(self.native.rows("delivery"))
                self.assertFalse(list(w.visible(dm.thread,g.grant.backends["codex"],role="responder")))
                self.assertFalse(list(w.visible(t,g.grant.backends["codex"])))
                self.assertEqual(replay(self.control).checksum(),j.checksum())
                if os.getenv("H01_EVIDENCE"):
                    dest=Path(os.environ["H01_EVIDENCE"])/"association.json"
                    packet=next(m for m,q in p.calls if m.envelope["role"]=="monolith")
                    dest.write_text(json.dumps(dict(synthetic=True,source=source,trigger=trigger,
                        unrelated=False,private_text_in_pointer=False,messages_posted=0,
                        request=packet.envelope["request"],earlier=hashed(original),
                        retrieved=hashed(lookup.read_text().strip())),indent=2)+"\n")
        self.drive(run,paired_dm=True,options=dict(workspace=True),scheduling=Scheduling(background=1))

    def test_C16_page_echo_or_forged_and_ablated(self):
        needle="渡船与泊位"
        # The random sentinel is ordinary book text. Long digit runs must
        # still be removed before admission, even when the test generated them.
        marker="p"+"".join(secrets.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(14))
        self.assertEqual(library.prepare("示例 123456789".encode())[1],1)
        book="一段关于"+needle+"的文字。"+marker
        n=self.native
        (n.id/"library/draft.md").unlink()  # the synthetic fixture only
        with session(self.control) as r:
            r.drain()
            library.offer(r,book,[],1)
        n.append("shell-output",stdout=canonical(library.page(book,"1")),exit=0)
        n.append("shell-output",stdout=canonical(library.page(book+"noise","1")),exit=0)
        actual=n.rows("shell-output")[0]["step_id"]
        trigger=self.gap(needle)
        async def run(j,t,g,p):
            self.assertTrue((await g.submit(invoke(t))).usable)
            entries=continuity(p.calls[0][1])["broadcast"]
            links=[e["value"] for e in entries if e["value"]["kind"]=="association"]
            if g.cfg.exploration:
                self.assertEqual(len(links),1)
                self.assertEqual(links[0]["data"]["origin"],"page echo")
                self.assertEqual(links[0]["refs"],[actual,trigger])
                self.assertNotIn(marker,canonical(links))
            else:
                self.assertEqual(links,[])
            self.assertEqual(self.count(),0)
        for on in (False,True):
            self.drive(run,options=dict(workspace=True),scheduling=Scheduling(exploration=on))
