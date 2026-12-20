"""Model-to-model relay, with explicit offline and separately approved live modes."""
from __future__ import annotations

import asyncio
import json
import sys

from continuity_fixture import AsyncCase, invoke
from pisces_h01.codec import Rejected, hashed
from pisces_h01.continuity.journal import replay, uuid4
from pisces_h01.continuity.scheduler import Scheduling
from pisces_h01.continuity.threads import Threads
from experiments.image_peer_relay import (FLASH,PRO,PEER_CUE,SOURCE_CUE,TASK,
                                           Wire,projection,keep_peer,trial_input)


def mock(model, cards):
    trial_input(model,cards)
    route="wait"
    ref=None
    if cards:
        route=cards[0]["excerpt"].strip(".").split()[-1]
        ref=cards[0]["ref"]
    vote=dict(route=route,citation=ref)
    return dict(vote=vote,model=model,usage={},wire_hash=hashed(cards),response_hash=hashed(vote))


class PeerRelay(AsyncCase):
    def matrix(self, api):
        results=[]
        for direction in ("east","west"):
            case=AsyncCase()
            case.setUp()
            try:
                async def run(j,t,g,p):
                    threads=Threads(j)
                    source=threads.open(SOURCE_CUE,delta=dict(note=SOURCE_CUE+": approved "+direction+"."))
                    source_ref=threads.get(source)[1].ref
                    flash_work=threads.open(SOURCE_CUE)
                    relay=threads.open(PEER_CUE)
                    subject=threads.open(PEER_CUE)

                    async def board(work,kind,ref,masked=False):
                        out=await g.submit(invoke(work,body=TASK))
                        self.assertTrue(out.usable,out)
                        pkt,req=p.calls[-1]
                        self.assertEqual(req["messages"][0]["content"],TASK)
                        return projection(pkt,req,kind,ref,masked=masked)

                    first=await board(flash_work,"workset",source_ref)
                    self.assertEqual(len(first),1)
                    flash=await asyncio.to_thread(api,FLASH,first)
                    self.assertEqual(flash["vote"],dict(route=direction,citation=source_ref),flash)
                    with self.assertRaisesRegex(Rejected,"relay_vote"):
                        keep_peer(j,relay,source_ref,dict(flash,vote=dict(route="east",citation=None)))
                    self.assertNotIn("impression",threads.get(relay)[1].data["material"])
                    ref=keep_peer(j,relay,source_ref,flash)
                    cards=await board(subject,"impression",ref)
                    self.assertEqual(len(cards),1,cards)
                    self.assertNotIn(source_ref,json.dumps(cards))
                    self.assertNotIn(SOURCE_CUE,json.dumps(cards))
                    pro=await asyncio.to_thread(api,PRO,cards)
                    self.assertEqual(pro["vote"],dict(route=direction,citation=ref),pro)
                    ablated=await board(subject,"impression",ref,masked=True)
                    control=await asyncio.to_thread(api,PRO,ablated)
                    self.assertEqual(control["vote"],dict(route="wait",citation=None),control)
                    swapped="west" if direction=="east" else "east"
                    threads.revise(source,1,dict(note=SOURCE_CUE+": corrected "+swapped+"."))
                    corrected=await board(subject,"impression",ref)
                    self.assertEqual(corrected,[])
                    after=await asyncio.to_thread(api,PRO,corrected)
                    self.assertEqual(after["vote"],dict(route="wait",citation=None),after)
                    self.assertEqual(replay(case.control).checksum(),j.checksum())
                    self.assertFalse(j.items("action"))
                    self.assertFalse(j.items("reply"))
                    results.append(dict(history=direction,flash=flash,pro=pro,masked=control,
                                        superseded=after,old_retained=bool(ref in j.events)))
                case.drive(run,calls=4,receive=1024,
                    scheduling=Scheduling(image_cognition=True,broadcast=False),
                    options=dict(workspace=True))
            finally:
                case.doCleanups()
        return results

    def test_live_request_shape_excludes_arbitrary_text_and_model(self):
        ref=uuid4()
        with self.assertRaisesRegex(Rejected,"trial_fixture_only"):
            trial_input(PRO,[dict(ref=ref,kind="impression",excerpt="unrelated user history")])
        with self.assertRaisesRegex(Rejected,"trial_input"):
            trial_input("other",[])
        self.assertEqual(trial_input(PRO,[])["workspace"],[])

    def test_peer_relay_masks_original_and_drops_stale_inference(self):
        self.assertEqual(len(self.matrix(mock)),2)


if __name__=="__main__":
    if len(sys.argv)!=3 or sys.argv[1]!="--apply-synthetic-only":
        sys.exit("Use unittest offline; live requires --apply-synthetic-only and a disposable key file.")
    try:
        transport=Wire(sys.argv[2])
        report=PeerRelay().matrix(transport)
        print(json.dumps(dict(mode="live_shadow",calls=transport.calls,
                              effects=0,arms=report),ensure_ascii=False,indent=2))
    except Rejected as exc:
        print(json.dumps(dict(mode="live_shadow",failure=str(exc),
                              calls=getattr(locals().get("transport"),"calls",0))))
        sys.exit(3)
