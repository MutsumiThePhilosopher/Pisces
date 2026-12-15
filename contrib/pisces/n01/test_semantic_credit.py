"""Ordinary request boundaries for delayed comparisons and resource readings."""
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Obj
import unittest

import torch

from . import accelerator,activities as a,decoding,episodes,experience_follow as f
from . import experience_outlook as out,semantic_credit as credit,working_memory as wm


class MeasuredWork(unittest.TestCase):
    def test_late_end_keeps_the_complete_answer_outside_the_thought(self):
        class Tokens:
            vocabulary = ["<think>","</think>","I could use the pointer.",
                          '{"tool":"mouse"}','{"question":"How will I know?"}',
                          '{"idea":"The delimiter is ', '"}']
            def encode(self,text,**_):
                return [self.vocabulary.index(text)]
            def decode(self,ids,**_):
                return "".join(self.vocabulary[i] for i in ids)
        tok = Tokens()
        for prefix in ([2,1],[0,2,3,1],[1,1]):
            start,answer = decoding.separate(tok,[*prefix,4])
            self.assertEqual(start,len(prefix))
            self.assertEqual(a.parse(answer),{"question":"How will I know?","refs":[],"args":{}})
        self.assertEqual(decoding.separate(tok,[0,2,3]),(3,""))
        self.assertEqual(decoding.separate(tok,[3,1]),(2,""))
        with self.assertRaises(ValueError):
            a.parse(decoding.separate(tok,[1,4,4])[1])
        for prefix in ([],[0,2,1]):
            offset,body = decoding.separate(tok,[*prefix,5,1,6])
            self.assertEqual((offset,a.decode(body)),(len(prefix),{"idea":"The delimiter is </think>"}))

    def test_late_boundary_does_not_pool_the_omitted_draft(self):
        from . import daily_adapter as d
        norm,layer = torch.nn.Identity(),torch.nn.Identity()
        language = Obj(layers=[Obj(post_attention_layernorm=layer)],norm=norm)
        model = Obj(device="cpu",model=Obj(language_model=language))
        packet = d.packet(torch.ones(1,d.WIDTH),torch.zeros(1,d.WIDTH),"state","turn")
        def plan(req):
            for n,number in [(10,0.),(1,70.),(1,80.),(1,2.),(1,2.)]:
                norm(layer(torch.full((1,n,d.WIDTH),number)))
            return dict(tokens=[10,5],answer_start=2,answer="{}",context="turn",truncated=False)
        worker = Obj(plan=plan,vision=Obj(model=model))
        reply = d.run(worker,dict(neural=packet))
        self.assertEqual(reply["neural"]["steps"],5)
        semantic = d.returned(reply["neural"],packet,reply)
        torch.testing.assert_close(semantic,torch.full_like(semantic,2.))

    def test_sampling_records_both_passes_and_excludes_the_prompt(self):
        p = decoding.profile(101,True)
        q = decoding.profile(101,False)
        self.assertEqual(p["answer"],q["answer"])
        self.assertIsNone(q["thinking"])
        self.assertNotEqual(p["thinking"]["seed"],p["answer"]["seed"])
        self.assertTrue(all(part["do_sample"] for part in (p["thinking"],p["answer"])))
        ids = torch.tensor([[3,5,6,6,5]])
        logits = torch.zeros(1,8)
        processor = decoding.Presence(2,p["thinking"]["presence_penalty"])
        self.assertTrue(torch.equal(processor(ids[:,:2],logits),logits))
        actual = processor(ids,logits)
        self.assertEqual(actual[0,3],0.)
        self.assertEqual(actual[0,6],actual[0,5])
        self.assertEqual(actual[0,6],-1.5)
        request = dict(op="plan",prompt="How has this observation changed?",limit=128,
                       read=[],revision="x",thinking=256,seed=p["thinking"]["seed"])
        wire = json.loads(accelerator.request(request,[]))
        self.assertEqual(decoding.profile(wire["seed"],bool(wire["thinking"])),p)

    def test_reconnect_does_not_inherit_the_previous_grant(self):
        with TemporaryDirectory() as root, socket.socket(socket.AF_UNIX) as peer:
            path = Path(root)/"compute.sock"
            peer.bind(str(path))
            path.chmod(0o600)
            meta = path.lstat()
            file = path.with_name(path.name+".lease.json")
            msg = dict(schema="compute-lease/1",socket=[meta.st_dev,meta.st_ino,meta.st_ctime_ns],
                       start=400,stop=1000,hourly=.4,limit=1.,prior=.4,reserved=.1)
            file.write_text(json.dumps(msg))
            file.chmod(0o600)
            snap = accelerator.allocation(path,950000000)
            self.assertEqual(snap["本次租期上限剩余秒"],50.)
            self.assertEqual(snap["尚未预留"],.5)
            self.assertIsNone(accelerator.allocation(path,1000000000))
            path.unlink()
            with socket.socket(socket.AF_UNIX) as replacement:
                replacement.bind(str(path))
                path.chmod(0o600)
                self.assertIsNone(accelerator.allocation(path,950000000))

    def test_latest_communication_is_separate_from_startup_and_credit(self):
        note = Obj(uid="updated",content=json.dumps(dict(event=dict(source="journal",version=2,
            kind="note",at=200,value=dict(text="A newer report.")))))
        incoming = wm.report(note,lambda _:"e1",260)
        snap = dict(when=300000000,data={"身份":"Initial report","初始说明时间UTC":"earlier",
            "可见外部记录":[incoming],"加速租期与拨款":{"本次租期上限剩余秒":132}},
            refs={"e1":"updated"},tools=[],trigger={"kinds":[]},history=1,default_refs=[])
        prompt = wm.prompt(snap,[])
        self.assertEqual(prompt.count("A newer report."),1)
        self.assertEqual(prompt.count("Initial report"),1)
        self.assertEqual(prompt.count("本次租期上限剩余秒"),1)
        self.assertIn("初始身份与职责说明原文",prompt)
        self.assertEqual(snap["common"]["已收到的外部报告_当前有效版本"][0][1]["版本"],2)

    def test_costs_separate_displayed_fields_from_reflections(self):
        log = Obj(history=Obj(events=[]))
        rows = {}
        log.read = rows.__getitem__
        for n,pixels in enumerate((["scene"],["scene"],["scene","detail"],[])):
            turn = "t"+str(n)
            for uid,x in [(turn,dict(kind="started",activity="x")),("m"+turn,dict(
                    kind="inference",turn=turn,op="plan",asked=1,delivered=5000001,
                    result=dict(tokens=[15,14],pixels=pixels,deliberation=dict(closed=n==3)))),
                    ("e"+turn,dict(kind="end",turn=turn,status="reflection"))]:
                rows[uid] = x
                log.history.events.append(Obj(uid=uid,speaker=a.LANGUAGE))
        effort = episodes.Effort()
        v = effort.reading(log,"x")
        self.assertEqual(v["其中自然结束"],1)
        self.assertEqual(v["图组与本活动上次完成时逐像素相同"],1)
        self.assertEqual((v["其中附图"],v["主动操作回执"],v["推理累计秒"]),(3,0,20.))
        self.assertEqual(effort.reading(log,"x"),v)

    def test_identical_recordings_cannot_be_independent_witnesses(self):
        # An unchanged desktop was observed twice before a new item appeared.
        net = f.Transition(12)
        for v in net.parameters():
            v.data.zero_()
        x = torch.zeros(4,sum(net.groups))
        z = torch.zeros(4,2560)
        z[1:3,0] = 1.
        z[3,0] = 9.
        memory = out.Memory(x,torch.tensor([1,3,5,7]),z,["a","b","c","d"])
        transitions = [f.Link("a","b",None,2,3,None),f.Link("b","c",None,4,5,None),
                       f.Link("c","d",None,6,7,None)]
        book = f.Bank.gather(memory,transitions,x[1:])
        feat = net.features(x[:1],z[:1],torch.tensor([6]),book)
        pred = net(feat,z[:1],book).value[0]
        vectors,meta = credit.precommit(net,book,feat,z[0],None,[0])
        self.assertEqual(meta["recency"],["b","c"])
        self.assertEqual(meta["probes"][0]["excluded"],2)
        self.assertTrue(torch.equal(vectors["without_0"],z[0]))
        packet = dict(key=x[0],predicted=pred,**vectors)
        forecast = dict(at=6,comparators=meta,consequences=dict(available=2,
                         matches=[dict(after="b",available=3)]))
        correct = credit.settle(packet,forecast,z[1],1.)
        wrong = credit.settle(packet,forecast,z[0],1.)
        self.assertGreater(correct["probes"][0]["improvement"],0)
        self.assertLess(wrong["probes"][0]["improvement"],0)
        self.assertEqual(correct["recent16"],0.)
        self.assertIsNone(credit.settle(dict(key=x[0],predicted=pred),{},z[1],1.))
        with self.assertRaises(ValueError):
            credit.precommit(net,book,feat,z[0],None,[2])
