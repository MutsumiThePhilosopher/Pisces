"""Cold state boundaries, changed-only scoring and online/cold agreement."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

enabled = all(importlib.util.find_spec(k) for k in ("torch","safetensors","numpy"))
if enabled:
    import torch
    from safetensors.torch import save_file
    from .duplex import Coordinator
    from .duplex_rival import attach
    from .relay import Models
    from .rival_exam import release,assess
    from .rival_turn import store,restore,respond
    from .rivals import Rivals
    from .test_relay import Surface


@unittest.skipUnless(enabled,"optional tensor packages")
class RivalTurn(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(4616)
        self.stream = Surface()
        self.stream.mem = self.stream.decoder.memory
        self.net = Rivals(self.stream.decoder.c).eval().requires_grad_(False)
        self.models = Models(self.stream,None,None,None,"a"*64)

    def test_earlier_questions_and_two_later_branches(self):
        for novel in (False,True):
            cases,index,raw = release(4628,64,novel)
            arr,qs = (json.loads(raw[k]) for k in ("arrivals","later"))
            for row,j in enumerate(index.tolist()):
                expected = [list(x) for x in cases[row].visible()[0]]
                self.assertEqual(arr[j],expected)
                self.assertEqual(qs[j],list(cases[row].visible()[1]))
                self.assertEqual(qs[j],qs[index[row^1]])
                self.assertEqual(sum(a!=b for a,b in zip(arr[j],arr[index[row^1]])),1)
                self.assertTrue(all(type(t) is str and type(dt) is int for t,dt in arr[j]))
                self.assertEqual(sum(a!=b for a,b in zip(cases[row].targets,cases[row^1].targets)),1)
            target = torch.tensor([item.targets for item in cases])
            x = torch.nn.functional.one_hot(target,8).float()
            scored,main = assess(dict(vote=x,pages=x[:,:,:7],action=target,
                                      origin=torch.tensor([c.positions for c in cases])),cases)
            self.assertTrue((main==1).all())
            self.assertEqual(scored["same"]["collateral"],0)
            self.assertEqual(scored["same"]["all_six"],64)
            self.assertEqual(scored["exchanged"]["pairs"]["all"]["joint"],0)
            self.assertEqual("earlier_unknown" in scored["same"]["pairs"],novel)

    def test_foreground_and_later_reader_agree(self):
        models = attach(self.models,self.net,"surface","b"*64)
        self.assertNotEqual(models.contract,self.models.contract)
        self.assertIs(self.models.stream.decoder.word,models.stream.decoder.word)
        self.assertIsNot(models.stream,self.stream)
        _,_,raw = release(72,2,True)
        rows = json.loads(raw["arrivals"])
        qs = json.loads(raw["later"])
        stored = store(models.stream,rows)
        later = respond(models.stream.stream,self.net,stored,qs,False)
        # Query vectors must also be projected through the same feature map.
        from .texture import WithTexture
        projected = WithTexture(self.stream,"surface")
        baseline = respond(projected,self.net,stored,qs,False)
        self.assertFalse(torch.equal(baseline["new.view"],later["new.view"]))
        for i,row in enumerate(rows):
            owner = Coordinator(models,clock=lambda:0.)
            agent = owner.loops[0]
            for j,(item,dt) in enumerate(row,1):
                agent.observe(j,item,dt,True)
            torch.testing.assert_close(agent.life.state[0],stored[i])
            for j,question in enumerate(qs[i]):
                work = owner.start(0,question)
                torch.testing.assert_close(work.view[0],baseline["new.view"][i,j])
                self.assertTrue(owner.discard(work))

    def test_invalid_construction_and_question_leaks(self):
        with self.assertRaises(ValueError):
            attach(self.models,self.net.train(),"surface","b"*64)
        with self.assertRaises(ValueError):
            store(self.stream,[[["a",0,4]]*8])
        with self.assertRaises(ValueError):
            store(self.stream,[[["a",True]]*8])
        with self.assertRaises(ValueError):
            respond(self.stream,None,None,[[["q","answer"]]*6])

    def test_extraneous_notes_and_nonmonotone_durations_refused(self):
        state = store(self.stream,[[["x",5]]*8])
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"m.safetensors"
            def read():
                return restore(path,self.stream.decoder.c,1)
            save_file(dict(memory=state),path)
            torch.testing.assert_close(read(),state)
            save_file(dict(memory=state),path,metadata={"extra":"hint"})
            with self.assertRaises(ValueError):
                read()
            save_file(dict(memory=state,notes=state.clone()),path)
            with self.assertRaises(ValueError):
                read()
            state[0,0,-2] = 0.
            save_file(dict(memory=state),path)
            with self.assertRaises(ValueError):
                read()
