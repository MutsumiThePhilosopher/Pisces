"""Small protocol checks. Nothing here opens a real seat or controller."""
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest

import torch

from . import (activities as a, desktop_bridge, desktop_input as inputs,
               desktop_keyboard as keyboard, episodes, knowledge, middle,
               native_memory as native, operations, ordinary, proposal_format,
               resident_cursor, theory_graph, witnesses)
from .basis import Cut, History, Record
from .conjecture import canonical,digest


def observed(uid,at,body,speaker,*,cuts=(),origin=None):
    return Record(uid,origin or uid,at,("self",),"receipt",canonical(body),
                  speaker=speaker,cuts=cuts)


class Sequences(unittest.TestCase):
    def setUp(self):
        self.steps = [dict(key="Ctrl+l"),dict(text="localhost"),dict(key="Enter")]
        self.plan = dict(id="input",tool="keys",args=dict(events=self.steps),activity="activity",
                         proposal="proposal",version=4,contract=inputs.WIRE,anchor=[],kind="issued")

    def test_partial_and_unknown_survive_a_lost_last_reply(self):
        plan = self.plan
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root/"run").mkdir(mode=0o700)
            log = operations.spool(root,plan["id"])
            self.assertIsNone(operations.recover_prefix(root,plan))
            self.assertEqual(operations.recover_prefix(root,dict(plan,kind="prepared"))["unsent"],[0,1,2])
            def step(i):
                return dict(id=inputs.identifier(plan,i),index=i,began=2+i,actual=self.steps[i],
                            basis=dict(focus="device"),status="unknown")
            complete = dict(step(0),status="input-confirmed",ended=3)
            log.write_text(canonical(step(0))+"\n"+canonical(complete)+"\n")
            seq = operations.recover_prefix(root,plan)
            self.assertEqual(inputs.receipt_ok(plan,seq),"partial")
            self.assertEqual(seq["unsent"],[1,2])
            with log.open("a") as out:
                out.write(canonical(step(1))+'\n{"incomplete"')
            seq = operations.recover_prefix(root,plan)
            self.assertEqual(inputs.receipt_ok(plan,seq),"unknown")
            self.assertEqual((seq["confirmed"],seq["unknown"],seq["unsent"]),(1,1,[2]))
            self.assertIsNone(operations.recover_prefix(root,dict(plan,version=5)))
            with self.assertRaises(ValueError):
                inputs.receipt_ok(plan,dict(seq,goal=True))
            self.assertIsNone(resident_cursor.result_of(dict(status="partial",actual_start=2,
                                                              actual_end=3))["device"])

    def test_cancel_during_prerequisite_preserves_unsent_suffix(self):
        h = operations.Cancellation()
        h.stop()
        import os,select
        fd = h.attach()
        try:
            self.assertTrue(select.select([fd],[],[],0)[0])
        finally:
            os.close(fd)
        self.assertFalse(keyboard.same(dict(client="editor"),dict(client="other")))
        self.assertFalse(keyboard.same(dict(client="editor",location=dict(target="one")),
                                      dict(client="editor",location=dict(target="two"))))
        self.assertFalse(keyboard.editable(dict(role="browser",location=dict(
                          role="password text",editable=True))))
        self.assertFalse(keyboard.legal(dict(role="editor"),dict(role="editor"),"Ctrl+s"))
        with self.assertRaises(ValueError):
            desktop_bridge.endpoint(dict(session="one",boundary="isolated",keyboard=True,location="at-spi",
                 clients=[{"class":"term","role":"terminal","exe":"/usr/bin/term"}]),dict(DISPLAY=":3"))

    def test_terminal_submission_uses_the_same_authority(self):
        target = dict(role="terminal",location={"role":"terminal"})
        grant = dict(role="terminal",submit=False)
        self.assertTrue(keyboard.legal(target,grant,"Ctrl+a"))
        for key in ("Enter","Ctrl+j","Ctrl+d"):
            self.assertFalse(keyboard.legal(target,grant,key))
            self.assertTrue(keyboard.legal(target,dict(grant,submit=True),key))

    def test_bridge_is_pinned_without_executing_it(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)/"relay"
            path.write_bytes(desktop_bridge.relay(["/bin/false"],"f"*64))
            path.chmod(0o600)
            self.assertEqual(desktop_bridge.verify(path)["scope"],operations.public_scope(path))
            path.write_bytes(path.read_bytes()+b"\n")
            with self.assertRaises(ValueError):
                desktop_bridge.verify(path)


class Grounds(unittest.TestCase):
    def setUp(self):
        h = History()
        for uid,root in [("display","frame"),("crop","frame"),("saved","receipt")]:
            h = h.commit(observed(uid,10,{},a.SOURCE,origin=root))
        self.h = h
        self.n = 10

    def snapshot(self):
        self.book = theory_graph.Notebook(self.h)
        snap = dict(middle="service",when=self.n,history=self.h.version,tools=["look"],
                    refs={"a":"display","b":"crop","c":"saved"},default_refs=["display"])
        self.book.knowledge.offer(self.h,snap)
        return snap

    def propose(self,**changes):
        snap = self.snapshot()
        req = a.parse(canonical(changes),snapshot=snap)
        _,refs = a.dispatchable(req,snap)
        at = self.n+1
        author = "reflection:"+str(at)
        rows = self.book.draft(self.h,req,snap,author,at)
        self.h = self.h.commit(observed(author,at,dict(request=req,refs=refs,premises=snap["premises"]),a.INNER))
        for r in rows:
            self.h = self.h.commit(r)
        self.n = at
        self.book.sync(self.h)
        return rows

    def status(self,uid,at=None):
        k = self.book.knowledge
        return k.current(self.h,uid,self.n if at is None else at)

    def test_alternate_ground_retraction_and_affected_plan(self):
        p,s = self.propose(claim=dict(subject="editor",relation="contains",object="a draft"),refs=["a"])
        k = self.book.knowledge.labels[p.uid]
        self.propose(support=dict(target=k),refs=["b"])
        self.assertEqual(self.status(p.uid)["independent"],1)
        self.propose(support=dict(target=k),refs=["c"])
        self.assertEqual(self.status(p.uid)["independent"],2)
        q, = self.propose(claim=dict(subject="buffer",relation="has",object="content"))
        child = self.book.knowledge.labels[q.uid]
        self.propose(support=dict(target=child,needs=[k]))
        with self.assertRaises(ValueError):
            self.propose(support=dict(target=k,needs=[child]))
        self.assertEqual(self.status(q.uid)["status"],"grounded")
        before = self.snapshot()
        host = SimpleNamespace(control_version=7,epoch=1,paused=lambda:False,permit=lambda:"admit",
                    activities=SimpleNamespace(get=lambda:dict(id="open",revision=1)),resident=None,
                    log=SimpleNamespace(history=self.h),theories=self.book)
        order = dict(control=7,owner=1,activity="open",version=1,beliefs=before["beliefs"])
        old = next(n for n,v in before["arguments"].items() if v==s.uid)
        r, = self.propose(revision=dict(target=old,mode="withdraw",reason="unclear crop"))
        host.log.history = self.h
        self.assertEqual(ordinary.Brain.check(host,order),"revised_explanation")
        self.assertIn(self.book.knowledge.authors[s.uid],
            resident_cursor.withdrawn(self.h,[asdict(c) for c in r.cuts],self.n))
        self.assertEqual(self.status(p.uid)["status"],"grounded")
        earlier = self.n
        self.propose(revision=dict(target=k,mode="world_changed",reason="newer buffer"),refs=["c"])
        self.assertEqual(self.status(p.uid,earlier)["status"],"grounded")
        self.assertEqual(self.status(p.uid)["status"],"retired")
        self.assertEqual(self.status(q.uid)["status"],"recheck")
        self.assertTrue(self.h.available("display",self.n))

    def test_conflict_is_neither_a_vote_nor_an_authority(self):
        claim = dict(subject="window",relation="is",object="active",holder="observer")
        p,_ = self.propose(claim=claim,refs=["a"])
        q,_ = self.propose(claim=dict(claim,negated=True,branch="hypothesis"),refs=["a"])
        self.assertEqual(self.status(p.uid)["status"],"grounded")
        self.assertEqual(self.status(q.uid)["status"],"hypothesis")
        f,_ = self.propose(claim=dict(claim,negated=True),refs=["c"])
        self.assertEqual(self.status(p.uid)["status"],"contested")
        label = self.book.knowledge.labels[f.uid]
        t = self.n
        self.propose(revision=dict(target=label,mode="misread",reason="wrong time"))
        self.assertEqual(self.status(p.uid)["status"],"grounded")
        self.assertEqual(self.status(f.uid,t)["status"],"retired")
        with self.assertRaises(ValueError):
            knowledge.Evidence.from_record(self.h,self.h.read(self.book.knowledge.authors[p.uid]))
        snap = dict(self.snapshot(),desktop_input=True)
        self.assertIn('"support"',proposal_format.build(snap))
        with self.assertRaises(ValueError):
            a.parse(canonical(dict(claim=claim,input="<photo>")),snapshot=snap)


class StoppedProjection(unittest.TestCase):
    def test_only_the_recorded_exact_transport_repeat_is_readable(self):
        from uuid import uuid4
        from . import normal_review as review,release
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE audit(seq INTEGER PRIMARY KEY,kind TEXT,body TEXT)")
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            trajectory_id = str(uuid4())
            (root/"trajectory.id").write_text(trajectory_id)
            output = root/"trajectories"/(trajectory_id[:8]+"-pisces")/"trajectory.jsonl"
            output.parent.mkdir(parents=True)
            def row(i):
                return canonical(dict(source="pisces-ledger",audit_seq=i,kind="event",content=str(i)))+"\n"
            def append(i):
                db.execute("INSERT INTO audit VALUES(?,?,?)",(i,"event",str(i)))
                with output.open("a") as f:
                    f.write(row(i))
            append(1)
            append(2)
            with output.open("a") as f:
                f.write(row(2))
            append(3)
            with self.assertRaises(ValueError):
                review.published_projection(db,root)
            cut = dict(projection=review.projection(db,root,account_repeats=True))
            data = dict(format=release.FORMAT,history=cut)
            manifest = root/"release.json"
            manifest.write_text(canonical(data))
            manifest.chmod(0o600)
            release.save_marker(root,dict(format=release.FORMAT,path=name,pin=digest(data),
                                          frontier=digest(cut)))
            append(4)
            self.assertEqual(review.published_projection(db,root),4)
            with output.open("a") as f:
                f.write(row(4))
            with self.assertRaises(ValueError):
                review.published_projection(db,root)
            changed = json.loads(row(2))
            changed["content"] = "changed"
            output.write_text(row(1)+row(2)+canonical(changed)+"\n"+row(3)+row(4))
            with self.assertRaises(ValueError):
                review.published_projection(db,root)


class CrossSegment(unittest.TestCase):
    def test_prompt_ends_at_the_last_presented_range(self):
        from . import working_memory
        prior = observed("editor",1,dict(event=dict(at=0,source="desk",
                         value=dict(text="saved a new file"))),witnesses.VERSION)
        log = SimpleNamespace(history=History().commit(prior))
        snap = dict(activity="draft",version=1,history=1,when=2,trigger=dict(refs=[]),
                    refs={},data={},state="earlier")
        work = ordinary.Work("turn",snap,text="Read this report.")
        tokenizer = SimpleNamespace(encode=lambda t,**kw:SimpleNamespace(ids=list(t)))
        data = working_memory.resume(log,native.Projection(),work,"version",tokenizer)
        last = data["spans"][-1]
        # The backend applies a trim to each user message. It must receive
        # the same text the owner has sealed, down to the final character.
        self.assertEqual(work.text,work.text.strip())
        self.assertEqual(len(work.text),last["to"])
        self.assertEqual(digest(work.text[last["from"]:]),last["content"])
        self.assertEqual(last["uid"],"editor")

    def test_partial_acknowledgement_and_old_version(self):
        d = episodes.PendingDelta("doc","v1","report",1,705,5)
        with self.assertRaises(ValueError):
            d.mark("adopted")
        d.present("v1",[0,300])
        d.mark("irrelevant",part=[0,300])
        self.assertEqual(d.next_range(False,False),[300,600])
        with self.assertRaises(ValueError):
            d.mark("contested",part=[300,600])
        d.present("v1",[300,600])
        d.mark("deferred","after save",part=[300,600])
        d.present("v1",[600,705])
        d.mark("adopted",part=[600,705])
        self.assertIsNone(d.next_range(False,False))
        self.assertEqual(d.next_range(False,True),[300,600])
        with self.assertRaises(ValueError):
            d.present("v2",[300,600])

    def test_budget_accumulates_and_corrections_arrive_at_a_boundary(self):
        def message(ref,v,txt,cut=()):
            return observed(ref,v,dict(event=dict(at=0,source="desk",value=dict(text=txt))),
                            witnesses.VERSION,cuts=cut)
        d = sqlite3.connect(":memory:")
        self.addCleanup(d.close)
        d.execute("CREATE TABLE neural_blob(id TEXT PRIMARY KEY,data BLOB NOT NULL)")
        d.execute("BEGIN")
        log = SimpleNamespace(db=d,history=History().commit(message("old",1,"previous")))
        p = native.Projection().sync(log)
        view = dict(activity="draft",history=1,when=2,trigger=dict(refs=[]),refs={})
        early = p.offer(log,view)
        started = observed("turn",2,dict(kind="started",activity="draft"),a.LANGUAGE)
        log.history = log.history.commit(started).commit(message("new",3,"corrected",(Cut("old"),)))
        self.assertEqual(p.offer(log,view),early)
        self.assertEqual(p.pending["old"].status,"received")
        bound = p.episode("draft").bind(Counter())
        w = ordinary.Work("turn",dict(state="initial"),text="prefix",asked=2,binding="manifest",
                          middle=dict(version="model",episode=bound,dependencies=["old"],spans=[]))
        w.neural = dict(seal="read")
        link = native.seal(log,w,None,"interrupted",5)
        log.history = log.history.commit(observed("calculation",5,
             dict(kind="inference",turn="turn",op="plan",asked=2,delivered=5,reasoning=link,result={}),
             a.LANGUAGE))
        p.sync(log)
        self.assertEqual(p.pending["old"].status,"superseded")
        fresh = p.offer(log,dict(view,history=log.history.version,when=6))
        self.assertEqual([(t.uid,t.status) for t,_,_ in fresh],[("new","received")])
        self.assertEqual(p.episode("draft").cost["us"],3)
        self.assertEqual(p.episode("draft").latest,"calculation")
        self.assertIsNone(p.episode("draft").thought)
        self.assertEqual(p.total,native.Projection().sync(log).total)

    def test_real_middle_math_zero_gate_mask_and_delayed_gradient(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(195)
            model = middle.Middle()
            x = torch.randn(2,3,middle.WIDTH)
            source = torch.randn(2,2,2,middle.WIDTH)
            fields = torch.randn(2,2,middle.FEATURES)
            bank = model.writer(source,fields,torch.tensor([[False,False],[True,True]]))
            output = model.read(x,bank)
            self.assertTrue(torch.equal(output,x))
            output[1].square().mean().backward()
            self.assertGreater(model.gate.grad.abs().item(),0)
            self.assertFalse(model.writer.write.weight.grad.count_nonzero())
            with torch.no_grad():
                model.gate.fill_(.01)
            out = model.read(x,model.writer(source,fields,bank.mask))
            self.assertTrue(torch.equal(out[0],x[0]))
            out[1].square().mean().backward()
            self.assertGreater(model.writer.write.weight.grad.norm(),0)
            self.assertTrue(torch.isfinite(out).all())
