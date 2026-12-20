"""The opt-in mount must change the files read by skills show, never the identity."""
from pathlib import Path

from continuity_fixture import AsyncCase
from native import BASE
from pisces_h01.codec import canonical,hashed
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import window
from pisces_h01.continuity.scheduler import Scheduling
from test_managed_native import bash
from test_native_history import settings,save


class Skills(AsyncCase):
    def test_installed_deferred_references_preserve_local_and_disable_eval(self):
        n=self.native
        linked=sorted((p.parent.name for p in (n.repo/"skills").glob("*/SKILL.md")))
        self.assertEqual(set(linked),{p.parent.name for p in (BASE/"skills").glob("*/SKILL.md")})
        raw=n.call("skills","show","chat").stdout
        self.assertIn("chat reply",raw)
        local=n.id/"skills"/"private-topic"
        local.mkdir()
        fence=chr(96)*3
        custom="---\nname: private-topic\ndescription: Personal reading notes\n---\n"
        custom+="I keep my argument about rainbow optics.\n"+fence+"bash\n#| eval: true\n"
        custom+="touch unexpected-eval\n"+fence+"\n"
        (local/"SKILL.md").write_text(custom)
        (n.work/".skillsrc").write_text("touch unexpected-source\n")
        self.assertTrue((n.id/"thinkers/retrieval/disabled").exists())
        docs={k:(BASE/"skills"/k/"SKILL.md").read_text().rstrip() for k in linked}
        run=("skills prompt\nskills --help\nskills show private-topic\ncontinuity help\n"+
             "for name in "+" ".join(linked)+'; do skills show "$name"; done\n'+
             "test ! -e unexpected-eval && test ! -e unexpected-source && printf OK-reference")
        async def scenario(j,t,g,p):
            async def serve(packet,activity,block):
                return bash(run if len(p.calls)==1 else "FINAL='done'")
            p.respond=serve
            async with Host(g,n) as host:
                result=await host.step(t)
            self.assertEqual(result.finish,"local_final",result)
            self.assertEqual(len(p.calls),2)
            a,b=[q for _,q in p.calls]
            self.assertNotIn(custom,canonical(a))
            content=b["messages"][-2]["content"]
            self.assertIn("OK-reference",content)
            self.assertIn("Local reference.",content)
            self.assertIn("continuity keep",content)
            self.assertIn(custom.strip(),content)
            for name,body in docs.items():
                self.assertTrue(body in content,(name,content[-600:]))
                self.assertNotIn(body,canonical(a))
            for residue in ("chat reply","chat send","I should reply","Playbooks I load","cowsay",
                            "curl -","1000 tokens","I'm reminded of","open a PR","First sentence carries"):
                self.assertNotIn(residue,content)
            save("skills.json",dict(links={k:hashed(v) for k,v in docs.items()},stock=hashed(raw),
                 custom=hashed(custom),eval=False,retrieval="disabled",render=content))
        self.drive(scenario,profile=window(settings(8)["profile"]),calls=8,
                   receive=15000,scheduling=Scheduling().window(),tool_seconds=20)
        self.assertEqual(n.call("skills","show","chat").stdout,raw)
        self.assertEqual((local/"SKILL.md").read_text(),custom)
        self.assertFalse((n.work/"unexpected-eval").exists())
        self.assertFalse((n.work/"unexpected-source").exists())
