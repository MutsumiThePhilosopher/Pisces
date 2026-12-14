"""Cold boundaries, intervention scoring and native-vocabulary controls."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

enabled = all(importlib.util.find_spec(x) for x in ("torch","safetensors","numpy"))
if enabled:
    import torch
    from safetensors.torch import save_file
    from .event_data import pack
    from .event_grade import arm,confirm_outputs,paired_changes,unshuffle
    from .event_score import score
    from .listen import choice_scores,language
    from .seal import build,materialize,orders
    from . import test_native
    from .slate import Resolver,Spec
    from .stream import memory_id,read,tick


@unittest.skipUnless(enabled,"torch, numpy and safetensors required")
class Seal(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(754)
        self.net = Resolver(Spec(width=12,rank=8,hidden=16,sketch=6,depth=1))
        self.mem = self.net.memory

    def test_disjoint_input_streams_and_matching_counterfactuals(self):
        with tempfile.TemporaryDirectory() as td:
            folder = Path(td)/"demo"
            make = build(folder,"dev",44,12)
            self.assertEqual(sorted(x.name for x in folder.iterdir()),["arrivals.json","evaluation.json","later.json"])
            a,q = [json.loads((folder/name).read_text()) for name in ("arrivals.json","later.json")]
            self.assertEqual(len(q),2*make["pairs"])
            self.assertTrue(all(len(x)==6 and all(type(s) is str for s in x) for x in q))
            self.assertTrue(all(len(e)==2 and type(e[0]) is str and type(e[1]) is int for h in a for e in h))
            idx,_ = orders(44,12)
            for i in range(12):
                x,y = idx.index(2*i),idx.index(2*i+1)
                self.assertEqual(q[x],q[y])
                self.assertEqual(sum(u!=v for u,v in zip(a[x],a[y],strict=True)),1)

    def test_unshuffle_recovers_exact_row_and_column(self):
        seed,n = 123,18
        order,columns = orders(seed,n)
        x = torch.arange(2*n*6*3).reshape(2*n,6,3)
        mess = torch.stack([x[j,idx] for j,idx in zip(order,columns)])
        self.assertTrue(torch.equal(unshuffle(dict(test=mess),seed,n)["test"],x))
        with self.assertRaises(ValueError):
            unshuffle(dict(short=mess[1:]),seed,n)

    def test_missing_observation_carries_silently(self):
        def encode(strings):
            self.assertEqual(strings,["abc"])
            return torch.randn(1,4,12)
        old = self.mem.empty(4)
        state,n = tick(self.mem,old,[("abc",3),None,("abc",2),None],encode)
        self.assertEqual(n,1)
        torch.testing.assert_close(state[0],state[2])
        self.assertFalse(state[1].any())
        self.assertFalse(old.any())
        with self.assertRaises(ValueError):
            tick(self.mem,old,[("abc",3,1)],encode)

    def test_only_occupied_state_may_cross(self):
        old = self.mem.empty(2)
        with tempfile.TemporaryDirectory() as td:
            f = str(Path(td)/"a.safetensors")
            save_file(dict(state=old),f)
            torch.testing.assert_close(read(f,self.net),old)
            save_file(dict(state=old,keys=torch.ones(2)),f)
            with self.assertRaises(ValueError):
                read(f,self.net)
            old[0,0,1] = 1.
            save_file(dict(state=old),f)
            with self.assertRaises(ValueError):
                read(f,self.net)
        before = memory_id(self.mem)
        self.mem.project.center.add_(1.)
        self.assertNotEqual(before,memory_id(self.mem))

    def test_unlisted_native_choice_misses_even_when_candidate_choice_correct(self):
        design,msg,q = materialize("dev",24,3)
        vocab = list({s for y in msg for s,dt in y}|{x for qs in q for x in qs})
        d = pack(design,{s:i for i,s in enumerate(vocab)},8)
        ids = torch.arange(8)
        native = torch.nn.functional.one_hot(d.target,10).float()*14.
        native[:,:,9] = 21.
        data = {"native."+k:y.reshape(6,6,*y.shape[1:]) for k,y in choice_scores(native.flatten(0,1),ids).items()}
        data.update({"native.action":d.target,"native.pages":d.pages.float(),"base.source":d.source})
        for arm_name in ("clear","cut_read"):
            data.update({s.replace("native.",arm_name+"."):v.clone() for s,v in data.items() if s.startswith("native.")})
        confirm_outputs(data,list(range(8)))
        bare,lexical = arm(data,"native")
        self.assertEqual(score(design,bare)["single"]["joint"]["success"],36)
        full = score(design,bare,native=lexical)
        self.assertEqual((full["outside_vocabulary"],full["single"]["joint"]["success"]),(36,0))
        self.assertEqual(full["wrong_over_90"]["success"],36)
        data["native.token"][0,0] = 2
        with self.assertRaises(ValueError):
            confirm_outputs(data,list(range(8)))

    def test_factored_cut_computation_equals_individual_passes(self):
        demo = test_native.Native()
        demo.setUp()
        reader,model,pipe = demo.reader,demo.model,demo.pipe
        text = [["ab","cd"],["ab","cd"]]
        z = torch.randn(2,2,16)
        ids = torch.arange(8)
        output = language(reader,model,pipe,z,text,ids,3)
        for i,k in enumerate(("ab","cd")):
            direct = reader(model,pipe,z[:,i],[k,k],read=False)
            torch.testing.assert_close(output["cut_read.pages"][:,i],direct.prediction.sigmoid())
            torch.testing.assert_close(output["cut_read.choice"][:,i],direct.logits[:,ids].softmax(-1))

    def test_paired_variation_grouped_by_background(self):
        d = paired_changes([1,1,0,1],[1,0,0,0])
        self.assertEqual((d["better"],d["worse"],d["mean"]),(2,0,.5))
        self.assertEqual(paired_changes([1,0],[1,0])["interval"],[0.,0.])
