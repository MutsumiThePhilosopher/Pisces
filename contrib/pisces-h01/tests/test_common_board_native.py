"""One existing signed board generation projected to two actual Gateway consumers."""
from dataclasses import replace
from copy import deepcopy
from unittest.mock import patch

from continuity_fixture import AsyncCase, Provider, invoke, message
from pisces_h01.codec import Rejected, canonical, hashed, key
from pisces_h01.continuity.journal import replay
from pisces_h01.continuity.policy import Backend
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from pisces_h01.continuity.workspace import optional, seen
from test_workspace import continuity


class NativeCommonBoard(AsyncCase):
    def exercise(self,enabled):
        async def run(j,_,g,p):
            ts=Threads(j)
            a=ts.open("First cognition",delta={"continuations":["Unfinished tide thought"]})
            b=ts.open("Second cognition",delta={"note":"Independent work"})
            private=ts.open("Restricted record",delta={"continuations":["Private sentinel"]},domains=("private",))
            source=ts.get(a)[1].ref
            root=ts.get(b)[1].ref
            world=optional("coverage_gap",{"reading":"Current world source"},[root],j.clock(),.88)
            board=g.compiler.workspace
            # Actual native journal inputs and world row, deterministic source-only
            # fixture for world collection. Workspace ranking stays real.
            collected=([world],"normal",3,8000,[],0)
            ia=invoke(a,preferred_backend="codex")
            ib=invoke(b,preferred_backend="deepseek")
            # Same labels are different stream identities and may compete independently.
            observations=[replace(message(a,k,"Shared sensor reading"),threads=(a,b)) for k in (1,2)]
            ids=await g.inbox.ingest(observations)
            self.assertEqual(j.get("inbox",ids[0]).ref,j.get("inbox",ids[1]).ref)
            def view(provider):
                pkt,wire=provider.calls[-1]
                return pkt,continuity(wire).get("image_workspace",[])
            peer=g.providers["deepseek"]
            with patch.object(board,"_collect",return_value=collected):
                first=await g.submit(ia)
                self.assertTrue(first.usable)
                packet_a,cards_a=view(p)
                before=j.get("cursor","board",required=True)
                second=await g.submit(ib)
                self.assertTrue(second.usable)
                packet_b,cards_b=view(peer)
                after=j.get("cursor","board",required=True)
                self.assertEqual(before.ref,after.ref)
                self.assertFalse(any(c["kind"]=="continuation" for c in cards_a))
                part_a,=[x for x in packet_a.manifest["included"] if x["kind"]=="image_workspace"]
                part_b,=[x for x in packet_b.manifest["included"] if x["kind"]=="image_workspace"]
                if not enabled:
                    self.assertNotEqual(part_a["refs"][-1],part_b["refs"][-1])
                    self.assertNotIn("common_board",part_a)
                    self.assertNotIn("common_board",part_b)
                    return
                # Red on ordinary legacy frame: distinct per-thread selection events.
                self.assertEqual(part_a["refs"][-1],part_b["refs"][-1])
                self.assertEqual(part_a["refs"][-1],before.ref)
                self.assertEqual(part_a["common_board"],before.ref)
                self.assertEqual(part_b["common_board"],before.ref)
                self.assertEqual({(c["kind"],tuple(c["refs"])) for c in cards_a},
                                 {(c["kind"],tuple(c["refs"])) for c in cards_b})
                self.assertEqual(sum(c["kind"]=="observation" for c in cards_a),2)
                self.assertEqual(len({c["id"] for c in cards_a}),3)
                self.assertTrue(any(c["kind"]=="coverage_gap" for c in cards_a))
                self.assertFalse([x for x in packet_a.manifest["included"] if x["kind"]=="broadcast"])
                self.assertEqual([x["id"] for x in j.detail(before.ref)["facts"]["ranked"]
                                  if x["reason"]=="capacity"],[key("common-native","common_continuation",a)])
                # Recomputed manifests cannot forge one source coordinate under
                # another same-event card id, even though body/ref can coincide.
                bad=deepcopy(packet_a.manifest)
                alias=next(x for x in bad["included"] if x["kind"]=="image_workspace")
                alias["native_cards"][0]["id"]=key("invented")
                forged=replace(packet_a,manifest=bad,
                               envelope=dict(packet_a.envelope,manifest_hash=hashed(bad)))
                with self.assertRaisesRegex(Rejected,"common_carrier"):
                    forged.validate(p.profile)
                self.assertNotIn("Private sentinel",canonical(cards_a+cards_b))
                self.assertNotIn(ts.get(private)[1].ref,canonical(packet_a.manifest))
                self.assertEqual(ts.get(a)[1].ref,source)
                self.assertNotIn("Unfinished tide thought",canonical(cards_b))
                self.assertTrue(g.valid(packet_a.envelope) and g.valid(packet_b.envelope))
                # Withdraw a shared input before changing the board selection. Old
                # generation must no longer authorize even without effect tags.
                await g.inbox.receive(replace(observations[0],revision=2,phase="deleted"))
                self.assertFalse(g.valid(packet_a.envelope))
                self.assertFalse(g.valid(packet_b.envelope))
                calls=len(p.calls)+len(peer.calls)
                await board.update()
                self.assertEqual(len(p.calls)+len(peer.calls),calls)
                self.assertNotEqual(j.get("cursor","board").ref,before.ref)
                continued=await g.submit(ia)
                self.assertTrue(continued.usable)
                new_a,ca=view(p)
                follow=await g.submit(ib)
                self.assertTrue(follow.usable)
                new_b,cb=view(peer)
                newboard=j.get("cursor","board",required=True)
                self.assertNotEqual(newboard.ref,before.ref)
                self.assertNotIn("Unfinished tide thought",canonical(cb))
                cont,=[c for c in ca if c["kind"]=="continuation"]
                self.assertIn("Unfinished tide thought",canonical(cont))
                aa,=[x for x in new_a.manifest["included"] if x["kind"]=="image_workspace"]
                bb,=[x for x in new_b.manifest["included"] if x["kind"]=="image_workspace"]
                self.assertEqual(aa["common_board"],newboard.ref)
                self.assertEqual(bb["common_board"],newboard.ref)
                self.assertFalse(any(c["ref"]==cont["refs"][0] for c in bb["native_cards"]))
                chosen,=[c for c in aa["native_cards"] if c["ref"]==cont["refs"][0]]
                self.assertEqual(j.get("access",seen(a,chosen["id"])).data["request"],continued.id)
                self.assertIsNone(j.get("access",seen(b,chosen["id"])))
                self.assertTrue(j.get("unit",first.id).data["presented"])  # historical fact retained
            self.assertEqual(replay(self.control).checksum(),j.checksum())
            self.assertFalse(j.items("action") or g.ledger.pending())
        flash=Backend("deepseek","deepseek-flash","text",6,("synthetic",),max_output=1024)
        options=dict(workspace=True)
        if enabled:
            options["common_attention"]=True
        self.drive(run,calls=12,receive=1024,extra=(Provider(flash),),
                   scheduling=Scheduling(image_cognition=True,image_recall=False),
                   options=options)

    def test_common_generation_drives_two_distinct_backend_packets(self):
        self.exercise(True)

    def test_default_keeps_legacy_request_elections(self):
        self.exercise(False)

    def test_archived_only_observation_retires_without_displacing_other_readers(self):
        async def run(j, old, g, p):
            threads = Threads(j)
            reader = threads.open("Current reader")
            dormant = threads.open("Deferred reader")
            threads.transition(dormant, 1, "dormant", "Deferred until later")
            retired = message(old, 18, "Archived-only observation")
            shared = replace(message(old, 19, "Shared observation"), threads=(old, reader))
            deferred = message(dormant, 20, "Deferred observation")
            await g.inbox.ingest([retired, shared, deferred])
            board = g.compiler.workspace

            def snapshot():
                return j.get("cursor", "board", required=True)

            def coordinate(source):
                return key("common-native", "common_observation", source.stream)

            retired_id, shared_id, deferred_id = map(coordinate, (retired, shared, deferred))
            with patch.object(board, "_collect", return_value=([], "normal", 3, 8000, [], 0)):
                first = await g.submit(invoke(old))
                self.assertTrue(first.usable)
                earlier = snapshot()
                self.assertEqual(set(earlier.data["selected"]), {retired_id, shared_id, deferred_id})
                self.assertEqual(
                    {card["body"]["content"] for card in continuity(p.calls[-1][1])["image_workspace"]},
                    {retired.content, shared.content},
                )
                retired_row = j.get("workspace", retired_id, required=True)
                thread, _ = threads.get(old)
                threads.transition(old, thread.version, "archived", "Finished receiving observations")
                self.assertFalse(board.alive(retired_row, retired_id))
                self.assertTrue(board.alive(j.get("workspace", shared_id), shared_id))
                self.assertTrue(board.alive(j.get("workspace", deferred_id), deferred_id))
                current = await g.submit(invoke(reader))
                self.assertTrue(current.usable)
                self.assertEqual(set(snapshot().data["selected"]), {shared_id, deferred_id})
                cards = continuity(p.calls[-1][1])["image_workspace"]
                self.assertEqual([card["body"]["content"] for card in cards], [shared.content])
                self.assertTrue(j.get("unit", first.id, required=True).data["presented"])
                self.assertIn(retired_id, j.detail(earlier.ref)["facts"]["added"])
                self.assertEqual(replay(self.control).checksum(), j.checksum())
        flash = Backend("deepseek", "deepseek-flash", "text", 4, ("synthetic",), max_output=1024)
        self.drive(run, calls=8, receive=1024, extra=(Provider(flash),),
                   scheduling=Scheduling(image_cognition=True, image_recall=False),
                   options=dict(workspace=True, common_attention=True))

    def test_mixed_inbox_cursor_never_downgrades_a_later_revision(self):
        async def run(j,a,g,p):
            ts=Threads(j)
            private=ts.open("Restricted source",domains=("private",))
            raw=message(a,1,"Public measurement")
            await g.inbox.receive(raw)
            first=await g.submit(invoke(a,preferred_backend="codex"))
            self.assertTrue(first.usable)
            original=p.calls[0][0]
            await g.inbox.receive(replace(message(private,2,"Private sentinel"),domain="private"))
            deletion=await g.inbox.receive(replace(raw,revision=2,phase="deleted"))
            self.assertIn("private",j.get("inbox",deletion).domains)
            self.assertFalse(g.valid(original.envelope))
            remaining=g.ledger.remaining()
            with self.assertRaisesRegex(Rejected,"export_denied"):
                await g.submit(invoke(a,preferred_backend="codex"))
            self.assertEqual(g.ledger.remaining(),remaining)
            self.assertEqual(len(p.calls),1)
            self.assertNotIn("Private sentinel",canonical(p.calls[0][1]))
            self.assertFalse(j.items("action") or g.ledger.pending())
            self.assertEqual(replay(self.control).checksum(),j.checksum())
        flash=Backend("deepseek","deepseek-flash","text",6,("synthetic",),max_output=1024)
        self.drive(run,calls=12,receive=1024,extra=(Provider(flash),),
                   scheduling=Scheduling(image_cognition=True,image_recall=False),
                   options=dict(workspace=True,common_attention=True))

    def test_common_mode_rejects_paired_instead_of_bypassing_it(self):
        flash=Backend("deepseek","deepseek-flash","text",3,("synthetic",),max_output=1024)
        async def never(*_):
            self.fail("must decline before model or board")
        with self.assertRaisesRegex(Rejected,"common_scope"):
            self.drive(never,calls=6,receive=1024,extra=(Provider(flash),),
                       scheduling=Scheduling(image_cognition=True,image_recall=False),
                       options=dict(workspace=True,common_attention=True),paired_dm=True)
