from continuity_fixture import AsyncCase
from deep_fixture import HTTP, call, chat, profile
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.deepseek import DeepSeek
from test_managed_native import bash


class Unparsed(AsyncCase):
    def test_bare_and_unterminated_text_yield_only_and_keep_real_tool(self):
        async def run(j,t,g,p):
            prior=call("sandbox_job","printf preserved > approved")
            broken=chr(96)*3+"bash\ntouch forbidden"
            link=HTTP([chat(tools=[prior]),chat("FINAL"),chat(broken),
                       chat(bash('cat approved > resumed\nFINAL="Done."'))])
            g.providers["deepseek"]=DeepSeek(p.profile,link)
            async with Host(g,self.native) as host:
                for total in (2,3):
                    stopped=await host.step(t)
                    self.assertEqual((stopped.finish,stopped.code,stopped.errors),
                                     ("proposal_rejected",78,[]))
                    self.assertEqual(len(link.calls),total)
                    self.assertFalse(g.ledger.pending())
                    self.assertFalse(g.draining)
                    self.assertEqual(len(j.items("action")),1)
                    self.assertFalse((self.native.work/"forbidden").exists())
                again=await host.step(t)
                self.assertEqual((again.finish,again.code),("local_final",0))
                self.assertEqual(len(link.calls),4)
                self.assertEqual((self.native.work/"resumed").read_text(),"preserved")
        self.drive(run,profile=profile())
