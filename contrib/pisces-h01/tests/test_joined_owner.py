"""Private-shaped grant with an inert channel. No provider, Slack or socket I/O."""
import asyncio
from dataclasses import replace
from unittest.mock import patch

import test_paired_public as approval
import test_public_tools as fixture
from continuity_fixture import AsyncCase,invoke
from pisces_h01.codec import Rejected,hashed
from pisces_h01.continuity import cognitive_view,dynamics_view
from pisces_h01.continuity.cognition_compute import choose_owner_backend,route_profile
from pisces_h01.continuity.gateway import Gateway
from pisces_h01.continuity.journal import Journal,change
from pisces_h01.continuity.local_concepts import encode
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.policy import Controls
from pisces_h01.continuity.threads import Threads
from sandbox.period_channel import Port,Remote
from sandbox.period_flash import Link


class JoinedOwner(AsyncCase):
    setUp=fixture.PublicTool.setUp

    def open_owner(self):
        case=approval.PublicBoundary()
        case.setUp()
        self.addCleanup(case.doCleanups)
        old=case.grant()
        grant=replace(old,event_dm=True,coalesce_ms=0,followups=False,scheduling=replace(
            old.scheduling, h02_dynamics=True, shared_mind=True, common_projection=True, measured_routing=True,
            self_model=getattr(self, "enable_self_model", False)))
        self.assertTrue(grant.research_inbox)
        control=Controls(grant,now=lambda:grant.until_ms-grant.duration_ms)
        journal=Journal(self.control)
        self.enterContext(journal.owner("sample",grant.id,domain=grant.purpose,policy={"fingerprint":grant.fingerprint}))
        self.assertEqual(grant.purpose,"private")
        terra=Remote(Port(None,None),grant.backends["codex"])
        flash=Link(terra,grant.backends["deepseek"])
        kw=dict(providers={"codex":terra,"deepseek":flash},mirror=terra.reserve,
                workspace=True,common_attention=True)
        for override in (dict(mirror=None),dict(common_attention=False),dict(memory_encoder=encode),
                         dict(workspace=None),dict(multi_reflections=True),dict(local_read_trials=True)):
            with self.assertRaises(Rejected):
                Gateway(journal,control,**dict(kw,**override))
        gate=Gateway(journal,control,**kw)
        terra.gate=gate
        gate.compiler.pair_digest=hashed("paired fixture")
        gate.mirror=Host(gate,None).before
        self.assertTrue(gate._paired_image_transport())
        self.assertTrue(gate.native_reflections and gate.multi_reflections and gate.common_attention)
        self.assertFalse(gate.reflections)
        self.assertIs(gate.image_cognition.memory_encoder,encode)
        return gate

    def test_channel_binding_and_fresh_only_routing(self):
        gate=self.open_owner()
        j=gate.j
        first=Threads(j).open()
        inv=invoke(first)
        self.assertEqual(choose_owner_backend(gate,inv),"codex")
        self.assertTrue(route_profile(gate,inv))
        self.assertEqual(gate.sessions.bind(inv,owner_choice="codex")["provider"],"codex")
        self.assertIsNone(route_profile(gate,inv))
        self.assertIsNone(choose_owner_backend(gate,inv))
        with self.assertRaises(Rejected):
            gate.sessions.bind(inv,owner_choice="deepseek")
        with self.assertRaises(Rejected):
            gate.sessions.bind(replace(inv,preferred_backend="deepseek"))
        second=invoke(Threads(j).open())
        # Room checks are authoritative on both legs.
        capacity=gate.ledger.capacity
        def exact(name,receive=None):
            if name=="codex":
                raise Rejected("provider_exhausted")
            return capacity(name,receive)
        with patch.object(gate.ledger,"capacity",side_effect=exact):
            self.assertEqual(choose_owner_backend(gate,second),"deepseek")
            self.assertIsNone(choose_owner_backend(gate,inv))
        gate.providers["codex"].closed=True
        self.assertIsNone(choose_owner_backend(gate,second))
        self.assertFalse(j.items("unit") or gate.runner)

    def test_shared_ceiling_does_not_starve_either_timing_sample(self):
        from pisces_h01.continuity.ledger import bound_receipt
        from pisces_h01.continuity.scheduler import Ready
        from pisces_h01.continuity.journal import replay,uuid4
        g=self.open_owner()
        j=g.j
        ts=Threads(j)
        first=ts.open()
        sequence=[]
        for i in range(7):
            tid=ts.open() if i else first
            previous=j.get("runtime",j.grant)
            runtime=dict(schema="pisces.period/2",epoch=j.epoch,subject=tid,state="admitted",flash_exploration=first)
            j.emit("focus.arbitration",[change("runtime",j.grant,previous,runtime)],[ts.get(tid)[0].ref])
            inv=invoke(tid)
            audit=route_profile(g,inv)
            lane=choose_owner_backend(g,inv,profile=audit["footprint"],audit=audit)
            sequence.append(lane)
            if i==6:
                self.assertEqual(audit["basis"],"elapsed_ms_high_confidence")
                self.assertEqual(lane,"deepseek")
                self.assertEqual([x["count"] for x in audit["observed"].values()],[3,3])
                break
            self.assertEqual(audit["basis"],"quota" if i else "first_exploration")
            binding=g.sessions.bind(inv,owner_choice=lane)
            p,rows=g.compiler.compile(inv,binding,uuid4(),g.ledger.remaining())
            plan=g.arbiter.decide([Ready(tid)])
            g.ledger.reserve(p,plan,g.arbiter.commit(plan),routing=audit)
            g.ledger.start(p,rows,g.inbox,p.envelope["payload_hash"])
            receipt=bound_receipt(p,"completed",effective=p.envelope["effort"],activity=uuid4(),response="Synthetic",
                                  usage=dict(in_tok=150,out_tok=20,cached=80,uncached=70),calls=1,retries=0)
            elapsed=500 if lane=="deepseek" else 1600
            g.arbiter.settle(tid,elapsed)
            g.ledger.settle(receipt,elapsed,g.arbiter.snapshot())
        self.assertEqual(sequence[:4],["deepseek","codex","codex","deepseek"])
        self.assertEqual(g.ledger.remaining(),g.grant.calls-6)
        self.assertFalse(g.ledger.pending() or j.items("reply") or j.items("part") or g.runner)
        self.assertEqual(j.checksum(),replay(self.control).checksum())

    def test_mid_turn_arrival_shared_draft_and_edit_across_fresh_owners(self):
        """Use both real context compilers and receipts, without a model or transport."""
        from pisces_h01.continuity.communication import CONVERSATION
        from pisces_h01.continuity.inbox import PairedEvent
        from pisces_h01.continuity.journal import replay, uuid4
        from pisces_h01.continuity.ledger import bound_receipt
        from pisces_h01.continuity.scheduler import Ready
        from pisces_h01.continuity.scope import RETRACTIONS

        g = self.open_owner()
        j, board = g.j, g.compiler.workspace
        threads = Threads(j)
        first, other, segment = threads.open(), threads.open(), uuid4()

        def arrive(text, revision=1):
            ref = j.emit("input.used", facts={"sample": True})
            row = j.emit("input.used", refs=[ref], facts={"sample": True})
            event = PairedEvent("paired.dm", segment, revision, j.clock(), text, "slack",
                                phase="final" if revision == 1 else "edited",
                                effects=(CONVERSATION,), refs=(ref, row),
                                pair_digest=g.compiler.pair_digest)
            asyncio.run(g.inbox.receive(event))
            return event.id

        def prepare(tid, lane):
            runtime = dict(schema="pisces.period/2", epoch=j.epoch, state="admitted",
                           subject=tid, flash_exploration=first)
            j.emit("focus.arbitration",
                   [change("runtime", j.grant, j.get("runtime", j.grant), runtime)],
                   [threads.get(tid)[0].ref])
            self.assertIsNotNone(g.dynamics.tick())
            board.refresh(reader=tid)
            inv = invoke(tid)
            backend = g.grant.backends[lane]
            route = route_profile(g, inv)
            choice = (choose_owner_backend(g, inv, profile=route["footprint"], audit=route)
                      if route else choose_owner_backend(g, inv))
            self.assertEqual(choice, lane if route else None)
            binding = g.sessions.bind(inv, owner_choice=choice)
            self.assertEqual(binding["provider"], lane)
            frame = g.image_cognition.frame(inv, backend)
            shared = cognitive_view.project(j, g.grant, inv, backend, board, frame=frame)
            packet, rows = g.compiler.compile(inv, binding, uuid4(), g.ledger.remaining(),
                                              image_frame=frame, shared_view=shared)
            packet.validate(backend)
            self.assertFalse(packet.manifest.get("first_reply"))
            self.assertIn(RETRACTIONS, packet.envelope["readset"])
            self.assertNotIn(CONVERSATION, packet.envelope["readset"])
            return packet, rows, route

        def finish(packet, rows, route):
            tid = packet.envelope["thread"]
            plan = g.arbiter.decide([Ready(tid)])
            g.ledger.reserve(packet, plan, g.arbiter.commit(plan), routing=route)
            g.ledger.start(packet, rows, g.inbox, packet.envelope["payload_hash"])
            receipt = bound_receipt(packet, "completed", effective=packet.envelope["effort"],
                                    activity=uuid4(), response="Synthetic result.",
                                    usage=dict(in_tok=150, out_tok=20, cached=80, uncached=70),
                                    remote_end=True, harness_end=True)
            g.arbiter.settle(tid, 175)
            settled = g.ledger.settle(receipt, 175, g.arbiter.snapshot())
            self.assertEqual(settled.data["state"], "completed")
            self.assertFalse(g.ledger.pending())

        before = prepare(first, "deepseek")
        self.assertEqual(before[2]["basis"], "first_exploration")
        self.assertFalse(before[0].manifest["shown"])
        incoming = arrive("The original trail")
        versions = before[0].envelope["readset"]
        self.assertTrue(g.inbox.deps.valid(versions))
        finish(*before)
        threads.revise(first, 1, dict(goal="Explore", next_action="Study the shore",
                                     note="At the base of a rock"),
                       unit=before[0].envelope["request"], versions=versions)
        preview = prepare(first, "deepseek")
        self.assertEqual(preview[0].manifest["shown"], [incoming])
        self.assertIsNone(preview[2])
        self.assertIsNone(j.get("access", "received." + incoming))

        selected = prepare(other, "codex")
        self.assertEqual(selected[2]["basis"], "quota")
        packet = selected[0]
        self.assertEqual(packet.manifest["shown"], [incoming])
        kinds = {item["kind"] for item in packet.manifest["included"]}
        self.assertLessEqual({"shared_working_memory", "shared_focus",
                              "image_workspace", "h02_state"}, kinds)
        for text in ("The original trail", "At the base of a rock", "Study the shore"):
            self.assertIn(text, str(packet.raw))
        finish(*selected)
        self.assertEqual(j.get("access", "received." + incoming).data["request"],
                         packet.envelope["request"])
        self.assertFalse(prepare(first, "deepseek")[0].manifest["shown"])
        edited = arrive("The corrected trail", 2)
        self.assertFalse(g.inbox.deps.valid(packet.envelope["readset"]))
        updated = prepare(other, "codex")[0]
        self.assertEqual(updated.manifest["shown"], [edited])
        self.assertIn("The corrected trail", str(updated.raw))
        for text in ("The original trail", "At the base of a rock", "Study the shore"):
            self.assertNotIn(text, str(updated.raw))
        self.assertEqual(len(j.items("unit")), 2)
        self.assertEqual(len(j.items("inbox")), 2)
        self.assertFalse(j.items("reply") or j.items("part") or j.items("action") or g.runner)
        self.assertEqual(j.checksum(), replay(self.control).checksum())

    def test_shared_focus_withdrawn_on_revision_without_reply_ticket(self):
        gate=self.open_owner()
        j=gate.j
        ts=Threads(j)
        reader=ts.open()
        other=ts.open("西岸",delta=dict(goal="Compare the shores",next_action="Sketch the west bank",note="图书馆"))
        runtime=dict(schema="pisces.period/2",epoch=j.epoch,subject=reader,state="admitted",flash_exploration=reader)
        j.emit("focus.arbitration",[change("runtime",j.grant,None,runtime)],[ts.get(reader)[0].ref])
        state=gate.dynamics.tick()
        self.assertEqual({n.id for n in state.nodes},{reader,other})
        inv=invoke(reader)
        self.assertEqual(choose_owner_backend(gate,inv),"deepseek")
        backend=gate.grant.backends["deepseek"]
        board=gate.compiler.workspace
        asyncio.run(board.update(reader=reader))
        frame=gate.image_cognition.frame(inv,backend)
        self.assertTrue(frame and frame["common_projection"])
        data,part=dynamics_view.present(gate,reader,backend.domains)
        self.assertEqual(data["thread"],reader)
        self.assertTrue(dynamics_view.live(gate,part,reader,backend.domains))
        self.assertIsNone(dynamics_view.present(gate,reader,["public"]))
        self.assertFalse(cognitive_view.project(j,gate.grant,inv,backend,board,frame=None))
        shared=cognitive_view.project(j,gate.grant,inv,backend,board,frame=frame)
        self.assertIn("work",shared,([x["kind"] for x in frame["cards"]],j.control.identity.name,
                                    j.control.cfg["identity_scope"]))
        self.assertEqual([x["value"]["thread"] for x in shared["work"]],[other])
        self.assertEqual([x["value"]["thread"] for x in shared["focus"]],[other])
        envelope=dict(grant=j.grant,role="monolith",thread=reader,provider=backend.provider,epoch=j.epoch)
        row=shared["work"][0]
        part=dict(view=row["binding"],domains=row["domains"],refs=row["refs"])
        self.assertTrue(cognitive_view.live(j,envelope,part,board))
        self.assertFalse(cognitive_view.live(j,dict(envelope,thread=other),part,board))
        ts.revise(other,ts.get(other)[0].version,dict(note="Revision"))
        self.assertFalse(cognitive_view.live(j,envelope,part,board))
        self.assertFalse(cognitive_view.project(j,gate.grant,inv,backend,board,frame=frame))
        self.assertFalse(j.items("unit") or j.items("reply") or j.items("part") or gate.runner)

    def test_initial_withdrawal_clock_is_current_until_first_change(self):
        from pisces_h01.continuity.scope import RETRACTIONS
        gate=self.open_owner()
        j=gate.j
        ts=Threads(j)
        reader,other=ts.open(),ts.open()
        deps=gate.inbox.deps.snapshot([RETRACTIONS])
        self.assertEqual(deps,{RETRACTIONS:0})
        ts.revise(other,1,dict(goal="Explore",next_action="Study the shore",note="Lighthouse"),versions=deps)
        runtime=dict(schema="pisces.period/2",epoch=j.epoch,subject=reader,state="admitted",flash_exploration=reader)
        j.emit("focus.arbitration",[change("runtime",j.grant,None,runtime)],[ts.get(reader)[0].ref])
        board=gate.compiler.workspace
        inv=invoke(reader)
        backend=gate.grant.backends["deepseek"]
        asyncio.run(board.update(reader=reader))
        frame=gate.image_cognition.frame(inv,backend)
        def project():
            return cognitive_view.project(j,gate.grant,inv,backend,board,frame=frame)
        rows=project()["work"]
        self.assertEqual([x["value"]["thread"] for x in rows],[other])
        row,=rows
        self.assertIn(RETRACTIONS,row["dependencies"])
        def recall():
            return gate.image_cognition._memory(set(backend.domains),"Lighthouse",include_intentions=True)
        self.assertTrue(recall())
        part=dict(view=row["binding"],domains=row["domains"],refs=row["refs"])
        envelope=dict(grant=j.grant,role="monolith",thread=reader,provider=backend.provider,epoch=j.epoch)
        self.assertTrue(cognitive_view.live(j,envelope,part,board))
        gate.inbox.deps.begin([RETRACTIONS])
        self.assertFalse(cognitive_view.live(j,envelope,part,board))
        self.assertFalse(recall())
        gate.inbox.deps.end([RETRACTIONS])
        self.assertTrue(cognitive_view.live(j,envelope,part,board))
        j.emit("input.used",[change("dependency",RETRACTIONS,None,dict(version=1))])
        self.assertFalse(cognitive_view.live(j,envelope,part,board))
        self.assertFalse(project())
        self.assertFalse(recall())
        again=gate.image_cognition.frame(inv,backend)
        self.assertFalse(any(c["body"].get("other_thread")==other for c in again["cards"]))
        self.assertFalse(j.items("unit") or j.items("reply") or gate.runner)
