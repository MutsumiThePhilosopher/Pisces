"""A real tiered recap may use the sole permit; it must not claim a thread's inbox."""
from continuity_fixture import AsyncCase, message
from pisces_h01.codec import canonical
from pisces_h01.continuity.native import Host
from test_managed_native import bash
import secrets


class ManagedRecap(AsyncCase):
    def test_M03_C10_summary_claim_is_local_and_new_input_waits_for_primary(self):
        n = self.native
        n.call("recap", n.root, "--context", "--raw-tail", "0")
        marker = "note"+secrets.token_hex(8)
        update = "amend"+secrets.token_hex(9)
        for i in range(11):
            n.append("thought",source="monolith",content=marker+str(i))
        async def scenario(j,t,g,p):
            rollups=n.log.parent/"rollups"
            seen=[]
            async def compose(packet,activity,q):
                role=packet.envelope["role"]
                seen.append(role)
                if role=="recap":
                    self.assertIn(marker,canonical(q))
                    self.assertNotIn(update,canonical(q))
                    self.assertFalse((rollups/".lock").exists())
                    self.assertEqual(packet.manifest["shown"],[])
                    self.assertEqual(sorted(g.ledger.pending()),[packet.envelope["request"]])
                    await g.inbox.receive(message(t,"new","more "+update))
                    return canonical(dict(summary="I left two notes unresolved.",themes=[],step_ids=[]))
                self.assertIn(update,canonical(q))
                return bash("FINAL='returned'")
            p.respond=compose
            await g.inbox.receive(message(t,"pre",update))
            async with Host(g,n) as host:
                res=await host.step(t)
                self.assertEqual(res.finish,"local_final",res)
                self.assertEqual(seen,["recap","monolith"])
                self.assertEqual(p.peak,1)
                self.assertEqual(len(res.units),2)
                self.assertEqual(len(g.ledger.current()),2)
                self.assertEqual(len(p.calls[1][0].manifest["shown"]),2)
                self.assertEqual(len(list(rollups.glob("t1/*.json"))),1)
                self.assertFalse((rollups/".lock").exists())
                self.assertFalse(list(g.inbox.relevant(t)))
        self.drive(scenario,options={"workspace":True})
