"""An outage, followed by a private wake with both a book and public access."""
from pathlib import Path
import os
import runpy
import subprocess
import tempfile
import time
from types import SimpleNamespace
import uuid
import unittest
from unittest.mock import Mock, patch

from native import BASE
from pisces_h01 import attention,library,native_model,soma
from pisces_h01.codec import Fault,Rejected,canonical,hashed,parse
from pisces_h01.config import write_private
from sandbox import (connected,focus,night_review,projection_stop,shelf,slack_operator,slack_pair,
                     vault,wake,web_gate)


def card(size):
    obj=dict(title="天文",summary="波",starts=[dict(topic="云",page=1)])
    n=size-len(canonical(obj).encode())
    for i in range(2,9):
        if n<140: break
        obj["starts"].append(dict(topic="星"*20,page=i))
        n=size-len(canonical(obj).encode())
    obj["summary"]+="海"*(n//3)+"."*(n%3)
    assert len(canonical(obj).encode())==size
    return obj


def seed(slot):
    raw=("A book on clouds and waves. "*400).strip()
    subprocess.run([BASE/"deploy/pisces-night","--offline",slot,"--once"],input=raw.encode(),
                   capture_output=True,check=True,timeout=110)
    return library.digest(raw.strip())


def outage(slot):
    cmd=runpy.run_path(str(BASE/"deploy/pisces-wake"))["wake"]
    app=runpy.run_path(str(BASE/"deploy/chatgpt-session"))
    original=app["turn"]
    def code(path):
        return app if Path(path).name=="chatgpt-session" else runpy.run_path(str(path))
    calls=[]
    def failure(auth,options,prompt):
        assert auth is None
        calls.append(1)
        if len(calls)==2:
            raise Fault("provider_worker_timeout")
        return original(auth,options,prompt)
    with vault.locked(slot,native_model.SIMULATED) as (base,info):
        p=focus.Period(slot,base,info,real=False)
        with patch.dict(cmd.__globals__,runpy=SimpleNamespace(run_path=code)), \
                patch.dict(app["launch"].__globals__,turn=failure):
            status=p.run(cmd)
    assert status["last"]["boundary"]["reason"]=="provider_worker_timeout"
    assert not status["pending"]
    identity=base/"checkpoints/v2/ids/pisces"
    assert soma.health(SimpleNamespace(identity=identity))["value"]=="error"


def challenge(slot,digest,record,size=633,*,test_model=None):
    cmd=runpy.run_path(str(BASE/"deploy/pisces-wake"))["wake"]
    app=runpy.run_path(str(BASE/"deploy/chatgpt-session"))
    original=app["turn"]
    def code(path):
        return app if Path(path).name=="chatgpt-session" else runpy.run_path(str(path))
    shelf.configure(slot,"--install",dict(sha256=digest,card=card(size)))
    original_reads=web_gate.Reads
    def reads(place,started,*,live,trial,duration):
        assert not live and not trial
        return original_reads(place,started,live=False,trial=True,duration=duration)
    def observe(auth,options,prompt):
        assert auth is None
        for m in prompt["messages"][:1]:
            for match,block in attention.blocks(m["content"]):
                d=parse(match[1])
                record.append((attention.tokens(block),d.get("library",{})))
        return (test_model or original)(auth,options,prompt)
    policy=canonical(dict(until=int(time.time())+10730,previous=2,shared_timeout=300,
                          shared_max_output=10000)).encode()
    start=slack_operator.Rehearsal.begin
    def arrive(self,*a,**kw):
        return start(self,*a,**kw) if record else None
    with patch.object(slack_operator.Rehearsal,"begin",arrive), \
         patch.object(web_gate,"Reads",reads), \
         patch.dict(cmd.__globals__,runpy=SimpleNamespace(run_path=code)), \
         patch.dict(app["launch"].__globals__,turn=observe):
        return connected.start(slot,False,cmd,lambda _:None,window_raw=policy)


class LowContext(unittest.TestCase):
    def test_T08_T12_repeated_shelf_offers_keep_the_same_draft_label(self):
        from pisces_h01.continuity import workspace
        draft=library.index("Same text across several checkpoints.")
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            visible=[]
            offers=[]
            for number in (1,64,65,66):
                meta=dict(edition=number,draft=draft,first=number==1,sources=[])
                write_private(folder/f"{number}.json",canonical(meta).encode())
                shown=library.library_command("shelf info",[],folder)
                self.assertEqual(shown,library.library_command("shelf list",[],folder))
                self.assertNotIn("edition",shown)
                self.assertTrue(library.matches_listing(shown,number,meta))
                self.assertTrue(library.matches_listing(dict(edition=number),number,meta))
                self.assertFalse(library.matches_listing(dict(edition=number-1),number,meta))
                self.assertFalse(library.matches_listing(shown,number+1,meta))
                # The public label can stay unchanged while the board pins a
                # different original catalogue event on each offer.
                ref=str(uuid.uuid4())
                original=Mock(return_value={"payload":library.shelf_record(folder)})
                reader=SimpleNamespace(db=object(),store=SimpleNamespace(
                    adapter=SimpleNamespace(original=original)))
                with patch.object(library,"context",return_value=dict(shown,ref=ref)):
                    row,=workspace.shelf(reader,123)
                original.assert_called_once_with(reader.db,ref)
                self.assertEqual(row["refs"],[ref])
                self.assertEqual(row["listing"],hashed([ref,meta]))
                self.assertNotIn(row["listing"],canonical(row["_data"]))
                self.assertNotIn("edition",row["_data"])
                self.assertEqual(row["_data"]["draft_status"],shown["draft_status"])
                visible.append((shown,row["id"],row["_data"]))
                offers.append((row["refs"][0],library.shelf_record(folder)["edition"]))
            self.assertEqual(visible[0][0]["draft_status"],"first_listing")
            self.assertEqual(visible[1][0]["draft_status"],"unchanged_since_first_listing")
            self.assertEqual(visible[1:], [visible[1]]*3)
            self.assertEqual([n for _,n in offers],[1,64,65,66])
            self.assertEqual(len({ref for ref,_ in offers}),4)

    def test_T08_T12_first_prompt_gate_exact_origin_and_bytes(self):
        source,key=(str(uuid.uuid4()) for _ in range(2))
        block=attention.render(key,[],dict(ref=source,edition=5))
        selection=dict(step_id=key,kind="h01.attention.selected",
                       payload=dict(library_ref=source,block_hash=attention.sha(block)))
        def call(text,role="user",ref=source):
            wake.verify_context(dict(messages=[dict(content=text,role=role)]),[selection],ref,5)
        call(block)
        for text in ("",block.replace(source,str(uuid.uuid4())),block+"\n"+block):
            with self.assertRaises(Rejected):
                call(text)
        with self.assertRaises(Rejected):
            call(block,"assistant")
        with self.assertRaises(Rejected):
            call(block,ref=str(uuid.uuid4()))
        # A historical prompt above is replayable. New prompts describe the
        # immutable text and bind the listing number to the signed offer only.
        offer=dict(kind="h01.library.offered",step_id=source,
                   payload=dict(edition=5,first=False,draft=dict(pages=14)))
        def verify(rows,**change):
            view=dict(ref=source,pages=14,draft_status="unchanged_since_first_listing")
            view.update(change)
            body=attention.render(key,[],view)
            selected=dict(selection,payload=dict(library_ref=source,block_hash=attention.sha(body)))
            wake.verify_context(dict(messages=[dict(content=body,role="user")]),rows+[selected],source,5)
        verify([offer])
        for rows in ([],[offer,offer],[dict(offer,step_id=key)],
                     [dict(offer,payload=dict(offer["payload"],edition=6))]):
            with self.assertRaises(Rejected):
                verify(rows)
        for change in (dict(draft_status="first_listing"),dict(edition=5),dict(pages=13)):
            with self.assertRaises(Rejected):
                verify([offer],**change)

    def test_T02_T10_T12_no_resume_after_ambiguous_private_effects(self):
        with tempfile.TemporaryDirectory() as tmp:
            store=slack_pair.Store(root=Path(tmp))
            for name in ("bot","recipient","identity"):
                write_private(store.root/name,b"{}")
            before=time.time()+1
            with store.locked():
                projection_stop.no_exchange(store,before)
                for name in ("cursor","recent","outbound","initiative","reserved-1",".new-x"):
                    p=store.root/name
                    write_private(p,b'{"at":12,"state":"delivered"}')
                    os.utime(p,(before+1,before+1))
                    with self.assertRaises(Rejected):
                        projection_stop.no_exchange(store,before)
                    p.unlink()
                write_private(store.root/"reserved-2",b'{"at":12,"state":"reserved"}')
                with self.assertRaises(Rejected):
                    projection_stop.no_exchange(store,before)

    def test_T02_T08_T09_oversize_card_requires_verified_shelf_pointer(self):
        with tempfile.TemporaryDirectory() as td:
            slot=str(Path(td)/"large")
            digest=seed(slot)
            outage(slot)
            seen=[]
            state=challenge(slot,digest,seen,1250)
            self.assertFalse(state["pending"] or state["issue"],state["issue"])
            self.assertTrue(state["last"]["complete"])
            estimate,reading=seen[0]
            self.assertLessEqual(estimate,600)
            self.assertNotIn("edition",reading)
            self.assertEqual(reading["draft_status"],"unchanged_since_first_listing")
            self.assertNotIn("book",reading)
            self.assertEqual(reading["catalogue"],library.book_link(card(1250)))
            self.assertFalse(reading["catalogue"]["full_card_presented"])
            self.assertTrue(night_review.review(slot,True)["verified"])

    def test_T02_T08_T09_T11_low_pressure_book_and_web_after_real_adapter_outage(self):
        with tempfile.TemporaryDirectory() as td:
            slot=str(Path(td)/"low")
            digest=seed(slot)
            outage(slot)
            recorded=[]
            result=challenge(slot,digest,recorded)
            summary=dict(complete=result["complete_rounds"] if "complete_rounds" in result else
                         int(bool((result.get("last") or {}).get("complete"))),
                         closed=result["closed"]["reason"],pending=result["pending"],
                         reserved=result["reserved"],issue=result.get("issue"),
                         requested=[dict(estimate=n,book_present=r.get("book")==card(633),
                          reference=bool(r.get("ref")),web=r.get("public_reads"),
                          window=bool(r.get("session"))) for n,r in recorded])
            if os.getenv("H01_EVIDENCE"):
                (Path(os.environ["H01_EVIDENCE"])/"low-context.json").write_text(canonical(summary)+"\n")
            self.assertFalse(result["issue"] or result["pending"],summary)
            self.assertTrue(result["last"]["complete"])
            self.assertTrue(recorded)
            n,r=recorded[0]
            self.assertLessEqual(n,600)
            self.assertNotIn("edition",r)
            self.assertEqual(r["draft_status"],"unchanged_since_first_listing")
            self.assertEqual(r["book"],card(633))
            self.assertIn("session",r)
            self.assertIn("public_reads",r)
            self.assertTrue(night_review.review(slot,True,measured=True)["verified"])
