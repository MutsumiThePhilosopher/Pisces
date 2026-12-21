"""Actual Gateway first reply with trusted synthetic pairing, no dispatcher."""
import json
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import replace
from unittest.mock import patch

import test_managed_direct as direct_fixture
from native_sources import observed, snapshot
from pisces_h01.codec import Rejected, canonical, hashed
from pisces_h01.continuity.direct import Paired
from pisces_h01.continuity.native import Host
from pisces_h01.continuity.providers.increment import state_apply, state_delta, write
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.workspace import optional
from test_native_sources import AsyncCase, Scheduling, Threads, invoke


class CurrentNativeCarrier(AsyncCase):
    setUp = direct_fixture.Direct.setUp
    post = direct_fixture.Direct.post

    def test_exact_alias_preserves_shared_provenance_and_workset(self):
        self.exercise("alias")

    def test_stale_alias_rejected_after_board_revision(self):
        self.exercise("stale")

    def test_without_image_presentation_keeps_shared_wire_body(self):
        self.exercise("fallback")

    def test_distinct_same_label_cards_preserve_both_sources(self):
        self.exercise("distinct")

    def exercise(self, arm):
        async def run(j, tid, gate, provider):
            threads = Threads(j)
            threads.revise(tid, 1, {"note": "Retain this stable comparison."})
            _, work = threads.get(tid)
            other=threads.open("Second source",delta={"note":"An independent measurement."}) if arm=="distinct" else None
            route=(tid,other) if other else (tid,)
            host=Host(gate,self.native) # don't start native dispatcher
            paired = Paired(host, self.store, self.start, route=lambda _: (route, ()))
            ticket = self.post("What did the gauge show?")
            self.assertEqual(await paired.poll(), ticket)
            reply = j.get("reply", ticket, required=True).data
            self.assertEqual(reply["author"], tid)
            source, = snapshot(j, (reply["source"],)).values()
            card = optional("coverage_gap", {"reading": "native reading"},
                            [work.ref], j.clock(), .9)
            board = gate.compiler.workspace
            cards=[card]
            if other:
                second=optional("coverage_gap",{"reading":"native reading","qualifier":"second source"},
                                [threads.get(other)[1].ref],j.clock(),.8)
                cards.append(second)
            collected = (cards, "normal", 4, 10000, [], 0)

            async def replace_board(packet, activity, wire):
                with patch.object(board, "_collect", return_value=([], "normal", 4, 10000, [], 0)):
                    board.refresh()
                return "a complete result"

            if arm == "stale":
                provider.respond = replace_board
            frame = gate.image_cognition.frame
            image_capacity = (patch.object(gate.image_cognition, "frame", side_effect=lambda inv, profile:
                                            frame(inv, profile, slots=0))
                              if arm == "fallback" else nullcontext())
            from pisces_h01.continuity import cognitive_view
            compile_packet=gate.compiler.compile
            comparative=[]
            def matched(*args,**kw):
                with patch.object(cognitive_view,"workspace_carrier",return_value=None):
                    baseline,baseline_rows=compile_packet(*args,**kw)
                candidate,candidate_rows=compile_packet(*args,**kw)
                comparative.append((baseline,baseline_rows,candidate,candidate_rows))
                return candidate,candidate_rows
            with patch.object(board, "_collect", return_value=collected), image_capacity, \
                    patch.object(gate.compiler,"compile",side_effect=matched):
                out = await gate.submit(invoke(tid))
            self.assertEqual(out.usable, arm != "stale", out.receipt.reason)
            self.assertIsNotNone(observed(j, out.id, (source,)))
            packet, wire = provider.calls[-1]
            self.assertEqual(packet.manifest["first_reply"]["ticket"], ticket)
            payload = json.loads(wire["messages"][-1]["content"].split("\n", 1)[1])
            baseline,old_rows,compiled,new_rows=comparative[-1]
            self.assertIs(compiled,packet)
            self.assertEqual(baseline.manifest["refs"],packet.manifest["refs"])
            self.assertEqual(baseline.manifest["domains"],packet.manifest["domains"])
            self.assertEqual(baseline.manifest["shown"],packet.manifest["shown"])
            self.assertEqual(baseline.envelope["readset"],packet.envelope["readset"])
            self.assertEqual(baseline.manifest["first_reply"],packet.manifest["first_reply"])
            self.assertEqual(old_rows,new_rows)
            old_data=json.loads(json.loads(baseline.raw)["messages"][-1]["content"].split("\n",1)[1])
            self.assertEqual(old_data.get("shared_working_memory"),payload.get("shared_working_memory"))
            self.assertEqual(old_data.get("image_workspace"),payload.get("image_workspace"))
            for proof in packet.manifest.get("shared_workspace_proofs",()):
                original,=[v for v in baseline.manifest["included"]
                           if v["kind"]=="shared_workspace" and v["view"]==proof["view"]]
                self.assertEqual(original,{k:v for k,v in proof.items() if k!="carrier"})
            if arm=="alias":
                self.assertGreater(len(baseline.raw),len(packet.raw))
                print("matched compiled raw bytes",len(baseline.raw),"->",len(packet.raw))

            if arm=="distinct":
                displayed=[c["body"] for c in payload.get("image_workspace",())
                           if c["kind"]=="coverage_gap"]+[c["data"] for c in payload.get("shared_workspace",())]
                self.assertEqual(len(displayed),2)
                self.assertEqual(sorted(c.get("qualifier","first") for c in displayed),
                                 ["first","second source"])
                proofs=packet.manifest.get("shared_workspace_proofs",())
                all_views=[x["view"] for x in proofs]+[x["view"] for x in packet.manifest["included"]
                                                       if x["kind"]=="shared_workspace"]
                self.assertEqual({x["card"] for x in all_views},{card["id"],second["id"]})
                self.assertEqual({x["work_ref"] for x in all_views},{work.ref,threads.get(other)[1].ref})
                self.assertEqual(replay(self.control).checksum(),j.checksum())
                return
            if arm == "fallback":
                self.assertNotIn("image_workspace", payload)
                shared, = [row for row in packet.manifest["included"]
                           if row["kind"] == "shared_workspace"]
                self.assertNotIn("wire_alias", shared)
                self.assertEqual(payload["shared_workspace"][0]["data"], card["_data"])
                self.assertEqual(payload["shared_working_memory"][0]["work_ref"], work.ref)
                return
            image, = [row for row in packet.manifest["included"]
                      if row["kind"] == "image_workspace"]
            self.assertFalse([row for row in packet.manifest["included"] if row["kind"]=="shared_workspace"])
            shared, = packet.manifest["shared_workspace_proofs"]
            native, = image["native_cards"]
            self.assertEqual(native["id"], card["id"])
            self.assertEqual((shared["view"]["card"], shared["view"]["card_ref"]),
                             (native["id"], native["ref"]))
            self.assertTrue({source.input_ref, work.ref, native["ref"]} <= set(shared["refs"]))
            image_item, = [row for row in payload["image_workspace"]
                           if row["refs"] == [native["ref"]]]
            self.assertEqual(image_item["body"], dict(card["_data"], source_refs=[work.ref]))
            self.assertNotIn("shared_workspace", payload)
            self.assertEqual(shared["carrier"],native)
            self.assertEqual(gate.j.get("unit",out.id).data["manifest"]["shared_workspace_proofs"],[shared])
            self.assertEqual(gate.j.get("unit",out.id).data["readset"],packet.envelope["readset"])
            if arm=="alias":
                for attr,value in (("hash","0"*64),("carrier",dict(native,hash="0"*64)),
                                   ("refs",[native["ref"]]),("view",dict(shared["view"],work_ref=native["ref"]))):
                    forged=deepcopy(packet.manifest)
                    forged["shared_workspace_proofs"][0][attr]=value
                    invalid=replace(packet,manifest=forged,
                                    envelope=dict(packet.envelope,manifest_hash=hashed(forged)))
                    with self.assertRaises(Rejected):
                        invalid.validate(provider.profile)
                old_state=dict(payload,shared_workspace=[dict(id=native["id"],ref=native["ref"],
                                     kind=card["kind"],data=card["_data"])])
                self.assertEqual(state_apply(old_state,write(state_delta(old_state,payload))),payload)
            self.assertTrue(set(shared["refs"])<=set(packet.manifest["refs"]))
            old=dict(payload,shared_workspace=[dict(id=native["id"],ref=native["ref"],kind=card["kind"],data=card["_data"])])
            self.assertGreater(len(canonical(old).encode())-len(canonical(payload).encode()),0)
            reconstructed=json.loads(packet.raw)
            reconstructed["messages"][-1]=write(old)
            savings=len(canonical(reconstructed).encode())-len(packet.raw)
            self.assertGreater(savings,0)
            print("exact duplicate reinserted into same packet",len(packet.raw),"+",savings,"bytes")
            from pisces_h01.continuity.workspace import seen
            access=gate.j.get("access",seen(tid,native["id"]))
            self.assertEqual(bool(access),arm!="stale")
            if access:
                self.assertEqual((access.data["ref"],access.data["request"]),(native["ref"],out.id))
            updates=[change for event in j.order if j.events[event]["kind"]=="workspace.consumed"
                     for change in j.detail(event)["changes"]
                     if change["collection"]=="access" and change["id"]==seen(tid,native["id"])]
            self.assertEqual(len(updates),int(arm!="stale"))
            self.assertEqual(payload["shared_working_memory"][0]["work_ref"], work.ref)
            self.assertEqual(payload["shared_working_memory"][0]["material"]["note"],
                             "Retain this stable comparison.")
            self.assertEqual(replay(self.control).checksum(),j.checksum())
            self.assertFalse(j.items("action") or self.native.rows("reply_claim"))
            self.assertFalse(any(method == "chat.postMessage" for method, _ in self.web.calls))

        self.drive(run, paired_dm=True, duration=240000, options={"workspace": True},
                   scheduling=Scheduling(shared_mind=True, unified_agency=True,
                                         image_cognition=True))
