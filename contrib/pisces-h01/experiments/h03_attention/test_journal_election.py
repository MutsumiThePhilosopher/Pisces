"""Actual two-provider Gateway presentations of one synthetic journal election."""
import json
from dataclasses import replace

from journal_election import SCHEMA, JournalElection
from native_sources import snapshot
from nominations import Nominations, Proposal
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.policy import Backend
from test_native_sources import (
    AsyncCase,
    Provider,
    Scheduling,
    Threads,
    invoke,
    message,
)


class CommonElection(AsyncCase):
    def test_two_gateway_consumers_share_election_and_filter_revision_without_revote(self):
        seen=[]
        async def model(packet,_activity,wire):
            body=json.loads(wire["messages"][-1]["content"].split("\n",1)[1])
            seen.append((packet,body))
            return "```bash\nFINAL='Observed signed synthetic input.'\n```"

        async def run(j,first,gate,provider):
            other=Threads(j).open("Independent local question")
            peer=lambda n,v:replace(message(first,n,v,affects=(f"gauge.{n}",)),threads=(first,other))
            a=peer(1,"East gauge measured three.")
            b=peer(2,"West gauge measured seven.")
            unique=message(first,3,"Only the first workset saw this.")
            ids=[await gate.inbox.receive(o) for o in (a,b,unique)]
            sources=snapshot(j,ids)
            roots={s.input_id:(root,s.revision) for root,s in sources.items()}
            def claim(i):
                root,rev=roots[ids[i]]
                return root,rev,{"input":ids[i]}
            board=Nominations({"gauges":"perception"})
            board.update("gauges",1,(Proposal("atomic-gauge-pair",(claim(0),claim(1)),.8),
                                     Proposal("local-observation",(claim(2),),.5)))
            bridge=JournalElection(j)
            selected=bridge.publish(board,1,ids)
            source_facts=j.detail(selected)["facts"]
            self.assertEqual(source_facts["experiment"],SCHEMA)
            with self.assertRaisesRegex(ValueError,"superseded"):
                bridge.publish(board,1,ids)

            completed=[]
            # Keep the native request compiler, admission, ledger and adapter
            # presentation path. No publisher/elector is called by consumers.
            with bridge.install(gate):
                completed.append(await gate.submit(invoke(first)))
                completed.append(await gate.submit(invoke(other)))
                self.assertTrue(all(x.usable for x in completed))
                self.assertFalse(gate.image_cognition.frame(invoke(other),
                    replace(provider.profile,domains=("private",))))
                await gate.inbox.receive(replace(a,revision=2,phase="edited",
                                                content="The east instrument was miscalibrated."))
                completed.append(await gate.submit(invoke(other)))
            self.assertTrue(all(x.usable for x in completed))
            self.assertEqual([x.receipt.provider for x in completed[:2]],["codex","deepseek"])
            (pa,one),(pb,two),(pc,after)=seen
            self.assertEqual(one["focus"]["thread"],first)
            self.assertEqual(two["focus"]["thread"],other)
            self.assertNotEqual(one["focus"]["work_ref"],two["focus"]["work_ref"])
            self.assertEqual(len(one["image_workspace"]),2)
            self.assertEqual(len(two["image_workspace"]),1)
            self.assertEqual(one["image_workspace"][0],two["image_workspace"][0])
            self.assertEqual(two["image_workspace"][0]["body"]["digest"],source_facts["digest"])
            self.assertEqual(two["image_workspace"][0]["body"]["generation"],1)
            self.assertNotIn("image_workspace",after) # no fragment of revised atomic pair
            self.assertIn("The east instrument was miscalibrated.",json.dumps(after))
            for packet in (pa,pb):
                native=[m for m in packet.manifest["included"] if m["kind"]=="image_workspace"]
                self.assertEqual(len(native),1)
                self.assertIn(selected,native[0]["refs"])
            self.assertFalse(any(m["kind"]=="image_workspace" for m in pc.manifest["included"]))
            signed=replay(self.control)
            self.assertEqual(signed.checksum(),j.checksum())
            outcomes=[]
            elections=[]
            for ref in signed.order:
                event,facts=signed.events[ref],signed.detail(ref)["facts"]
                if event["kind"]=="workspace.selected" and facts.get("experiment")==SCHEMA:
                    elections.append(ref)
                if event["kind"]=="workspace.consumed" and selected in event["refs"]:
                    outcomes.append(ref)
            self.assertEqual(elections,[selected])
            self.assertEqual(len(outcomes),2)
            self.assertTrue(all(signed.detail(ref)["facts"]["stage"]=="presented" for ref in outcomes))
            self.assertTrue(all(signed.get("unit",p.id).data["presented"] is not None for p in completed))
        terra=Backend("codex","gpt-offline-terra","codex_ephemeral",6,("synthetic",),max_output=1024)
        flash=Backend("deepseek","deepseek-flash","text",6,("synthetic",),max_output=1024)
        self.drive(run,respond=model,calls=12,receive=1024,profile=terra,
                   extra=(Provider(flash,model),),scheduling=Scheduling(image_cognition=True),
                   options={"workspace":True})
