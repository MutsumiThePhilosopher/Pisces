"""Natural expression, temporal access, learned links and ordinary reconstruction."""
import importlib.util
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import unittest

from . import activities as a
from .conjecture import digest,canonical

enabled = all(importlib.util.find_spec(m) for m in ("torch","safetensors","numpy"))
if enabled:
    import torch
    from torch.nn import functional as F
    from . import (associative as assoc,association_fit as study,decoding,ordinary,working_memory as wm,
                   native_memory as native,proposal_format,operations,middle_service,trajectory as tr)
    from .basis import History,Record,Cut


def scene(**changes):
    base = dict(implicit="local",middle="frozen",desktop_input=True,refs={},
              default_refs=[],tools=["mouse","look","keys"],theories={},trigger={"refs":[]},
              data={},state="here",activity="writing",history=0,when=10)
    return dict(base,**changes)


@unittest.skipUnless(enabled,"torch and safetensors required")
class Natural(unittest.TestCase):
    def test_examples_are_not_commands(self):
        snap = scene()
        action = canonical(dict(input="<click 75 110>"))
        for raw in ("我还在想。", "例子 "+action,"<think>我想到：</think>"+action,
                    "\x60\x60\x60json\n"+action+"\n\x60\x60\x60", "“"+action+"”", "<Ctrl+s>",
                    "我看见一条提示。\n"+action):
            p = a.parse(raw,snapshot=snap)
            self.assertEqual(p["prose"],raw)
            self.assertFalse({"tool","finding","idea","concept","bridge","claim"} & p.keys())
            self.assertEqual(a.dispatchable(p,snap),({},[]))
        parsed = a.parse(action,snapshot=snap)
        self.assertEqual(parsed["tool"],"mouse")
        req,refs = a.dispatchable(parsed,snap)
        self.assertEqual(req,dict(action="click",x=75,y=110))
        operations.validate("mouse",req)
        with self.assertRaises(ValueError):
            a.parse(action,True,snapshot=snap)
        with self.assertRaises(ValueError):
            a.parse(action[:-2],snapshot=snap)
        with self.assertRaises(ValueError):
            a.parse("我还在想。",snapshot={})

    def test_clipped_text_remains_provisional(self):
        phrase = "我还不确定。"*1500
        data = a.parse(phrase,True,snapshot=scene())
        self.assertTrue(data["partial"])
        self.assertLessEqual(len(data["prose"]),896)
        self.assertNotIn("tool",data)
        self.assertNotIn("tool",a.parse(" ",snapshot=scene()))

    def test_no_delimiter_reparse_and_no_registration_form(self):
        s = scene(refs={"r1":"one"})
        binding = proposal_format.build(s)
        self.assertTrue(decoding.natural(binding))
        old = proposal_format.build(dict(s,implicit=None))
        self.assertNotEqual(proposal_format.binding(old),proposal_format.binding(binding))
        old_modes = json.loads(old)["anyOf"]
        options = json.loads(binding[len(decoding.FREE):])["anyOf"]
        self.assertTrue(any("concept" in o["properties"] for o in old_modes))
        self.assertFalse(any("concept" in o["properties"] or "bridge" in o["properties"] for o in options))
        self.assertTrue(any("revision" in o["properties"] or "claim" in o["properties"] for o in options))
        tok = SimpleNamespace(decode=lambda ids,**kw:"</think>"+canonical({"input":"<photo>"}))
        mask = SimpleNamespace(schema=binding,closed=lambda ids:True)
        start,raw = decoding.answer(tok,[3,7,9],mask)
        self.assertEqual(start,0)
        self.assertNotIn("tool",a.parse(raw,snapshot=s))
        if importlib.util.find_spec("llguidance"):
            from llguidance import LLMatcher
            self.assertFalse(LLMatcher.validate_grammar(decoding.grammar(binding)))

    def test_input_control_still_checks_authority(self):
        p = a.parse('{"input":"<photo>"}',snapshot=scene())
        self.assertEqual(a.dispatchable(p,scene()),({},[]))
        with self.assertRaises(ValueError):
            a.dispatchable(p,scene(tools=[]))
        with self.assertRaises(ValueError):
            a.parse('{"tool":"mouse"}',snapshot=scene())
        self.assertFalse(a.parse('{}',snapshot=scene()).get("tool"))


@unittest.skipUnless(enabled,"torch and safetensors required")
class Completion(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(":memory:")
        self.addCleanup(self.db.close)
        self.db.execute("CREATE TABLE neural_blob(id TEXT PRIMARY KEY,data BLOB NOT NULL)")
        self.db.execute("BEGIN")
        self.log = SimpleNamespace(db=self.db,history=History())
        self.log.read = lambda uid:json.loads(self.log.history.read(uid).content)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(773)
            self.model = assoc.Codebook()
            self.features = F.normalize(torch.randn(12,assoc.WIDTH))
            self.model.start(self.features)
        self.mem = assoc.Memory("local",self.model,{})
        self.index = native.Projection(implicit=self.mem)
        self.first = "我看到标题前有个星号。"
        self.other = "保存后它就消失了。"
        self.cue = "文件标题又多了一个小星星。"

    def add(self,uid,source,body,cuts=(),when=None):
        h = self.log.history
        rec = Record(uid,uid,when if when is not None else h.version+1,("self",),
                    "receipt",canonical(body),cuts=tuple(Cut(a) for a in cuts),speaker=source)
        self.log.history = h.commit(rec)
        return rec

    def snapshot(self):
        n = self.log.history.version
        return scene(when=n,history=n)

    def store(self,uid,turn,text,feature,*,refs=(),field="prose"):
        req = a.parse(text,snapshot=scene()) if field=="prose" else {field:text}
        self.add(uid,a.INNER,dict(kind="reflection",turn=turn,request=req,refs=list(refs)))
        self.mem.cache[digest(text)] = self.features[feature]

    def prepare(self):
        self.store("a","older",self.first,0)
        self.store("b","older",self.other,1)
        self.store("c","recent",self.cue,0)
        self.index.sync(self.log)

    def test_immediate_episodic_completion_with_no_registration(self):
        self.prepare()
        result = self.mem.recall(self.log.history,self.snapshot())
        self.assertEqual([x.text for x in result.items],[self.first,self.other])
        self.assertEqual(len(result.bindings["activation"]),assoc.ACTIVE)
        self.assertEqual(result.bindings["coactive"],2)
        self.assertCountEqual(result.dependencies,["a","b","c"])
        self.assertTrue(all("暂定" in row["性质"] for row in result.quotes()))
        self.add("changed","external",{},cuts=["b"])
        self.index.sync(self.log)
        updated = self.mem.recall(self.log.history,self.snapshot())
        self.assertEqual([x.text for x in updated.items],[self.first])
        self.assertNotIn("activation",updated.bindings)
        self.assertNotIn("b",updated.dependencies)
        self.assertEqual(self.mem.recall(self.log.history,scene(when=3,history=3)),result)

    def test_no_future_cached_inactive_or_retired_indirect_cues(self):
        self.add("source","external",{})
        self.store("a","older",self.first,0,refs=["source"])
        self.store("c","recent",self.cue,0)
        self.index.sync(self.log)
        self.assertIsNone(self.mem.recall(self.log.history,scene(when=2,history=2)))
        self.assertIsNone(self.mem.recall(self.log.history,scene(when=2,history=3)))
        self.assertIsNotNone(self.mem.recall(self.log.history,self.snapshot()))
        self.add("rev","external",{},cuts=["source"])
        self.assertIsNone(self.mem.recall(self.log.history,self.snapshot()))

    def test_field_revision_does_not_rewrite_the_occurrence(self):
        self.store("a","older",self.first,0,field="idea")
        ref = assoc.reappraisal.claim("a","idea")
        self.add(ref,assoc.reappraisal.VERSION,{"text":self.first})
        self.store("b","recent",self.cue,0)
        self.index.sync(self.log)
        self.assertIn(ref,self.mem.recall(self.log.history,self.snapshot()).dependencies)
        self.add("replace","revision",{},cuts=[ref])
        self.assertIsNone(self.mem.recall(self.log.history,self.snapshot()))
        self.assertIsNotNone(self.log.history.available("a",4))

    def test_association_only_on_registered_math_receipt_and_prefix(self):
        self.store("a","older",self.first,0)
        self.store("b","recent",self.cue,0)
        self.mem.cache.clear()
        self.index.sync(self.log)
        snap = self.snapshot()
        passages = self.mem.missing(self.log.history,snap)
        self.assertEqual(passages,[self.cue,self.first])
        evidence = assoc.pack_rows([digest(t) for t in passages],self.features[:2],"local")
        self.assertIsNone(self.mem.recall(self.log.history,snap))
        link = tr.attachment(self.db,canonical(evidence).encode())
        self.add("math",a.LANGUAGE,dict(kind="inference",op="associate",turn="later",
                        response=digest(evidence),association=link))
        self.index.sync(self.log)
        self.assertFalse(self.mem.missing(self.log.history,self.snapshot()))
        hit = self.mem.recall(self.log.history,self.snapshot())
        frozen = native.Projection(implicit=assoc.Memory("local",self.model,{})).sync(self.log)
        self.assertEqual(hit,frozen.implicit.recall(self.log.history,self.snapshot()))
        with self.assertRaises(ValueError):
            self.mem.accept(evidence,passages[::-1])
        with self.assertRaises(ValueError):
            self.mem.accept(dict(evidence,version="other"))
        self.add("changed",a.LANGUAGE,dict(kind="inference",op="associate",turn="later",
                        response="wrong",association=link))
        with self.assertRaises(ValueError):
            frozen.sync(self.log)

    def test_h16_and_prompt_are_tentative_and_not_evidence_refs(self):
        self.prepare()
        work = ordinary.Work("next",self.snapshot(),text="这次呢？")
        tok = SimpleNamespace(encode=lambda s,**kw: SimpleNamespace(ids=[0]*len(s)))
        req = wm.resume(self.log,self.index,work,"frozen",tok)
        middle_service.check(work.neural,req)
        self.assertEqual([p["kind"] for p in req["spans"]],["prose","association","association"])
        self.assertEqual([p["status"] for p in req["records"]],["tentative"]*3)
        self.assertEqual(work.snapshot["refs"],{})
        self.assertEqual(work.snapshot["delta_refs"],{})
        self.assertIn(self.other,work.text)
        self.assertCountEqual(req["dependencies"],["a","b","c"])
        self.assertEqual(self.log.history.version,3)

    def test_old_output_notes_remain_history_in_both_paths(self):
        from . import desktop_input, reappraisal
        self.first = '以前用 {"tool":"look","args":{}} 查看画面。'
        self.other = "那时也能按坐标点击。"
        self.prepare()
        snap = self.snapshot()
        snap.update(motor=desktop_input.MOTOR,pose={"point":[40,60]},
                    reviews={"q1":{"visible":{"当时写下":self.other}}})
        snap["data"] = {"身份":"测试","系统回环_混合声道":[]}
        tok = SimpleNamespace(encode=lambda s,**kw: SimpleNamespace(ids=[0]*len(s)))
        w = ordinary.Work("next",snap,text=wm.prompt(snap,[]))
        req = wm.resume(self.log,self.index,w,"frozen",tok)
        middle_service.check(w.neural,req)
        before,now = w.text.split("本轮输入方式\n")
        self.assertIn(self.other,before)
        self.assertNotIn("可用 corrects",before)
        self.assertNotIn("没有变化用 {}",before)
        self.assertIn("可用 corrects",reappraisal.reminder(dict(snap,implicit=None)))
        self.assertIn("<右100>",now)
        self.assertNotIn("<右100>",before)
        self.assertIn(a.NATURAL,now)
        self.assertNotIn("tool",now)
        old = next(x for x in req["spans"] if x["uid"]=="a")
        quote = json.loads(before[old["from"]:old["to"]])
        self.assertEqual(quote["原文节选"],self.first)
        record = next(x for x in req["records"] if x["source"]=="a")
        self.assertEqual(json.loads(record["text"]),quote)
        self.assertIn("历史原文",quote["性质"])
        self.assertEqual(self.log.history.version,3)

    def test_features_are_differentiable_and_edges_directed(self):
        model = assoc.Codebook()
        model.start(self.features)
        score = model.score(self.features[:3],self.features[3:7])
        score.sum().backward()
        self.assertGreater(float(model.atoms.grad.norm()),0.)
        self.assertGreater(float(model.edges.grad.norm()),0.)
        with torch.no_grad():
            model.edges.add_(model.edges.grad)
            rev = model.score(self.features[3:7],self.features[:3])
            self.assertFalse(torch.allclose(rev.T,model.score(self.features[:3],self.features[3:7])))
            self.assertTrue((model(self.features).count_nonzero(1)==assoc.ACTIVE).all())

    def test_temporal_splits_exclude_repeated_sides_and_self_matches(self):
        rows = [dict(episode=k,seq=n,kind="prose",text=t) for n,(k,t) in enumerate(
                 (("1","old"),("2","old"),("2","new"),("2","new"),("2","later"),("3","future")),1)]
        clean = study.tables(rows,1,5)
        self.assertEqual(clean,{(digest("new"),digest("later"),"prose","prose"):"2"})
