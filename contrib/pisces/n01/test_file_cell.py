from tempfile import TemporaryDirectory
from pathlib import Path
import importlib.util
import unittest

enabled = all(importlib.util.find_spec(k) for k in ("torch","numpy","safetensors"))
if enabled:
    from safetensors.torch import save_file
    import torch

    from . import file_cues,file_scene
    from .file_cell import Cell,Desks,objective,matches,assess
    from .file_cues import forms,read
    from .backbone import file_id
    from .semantic import fingerprint


@unittest.skipUnless(enabled,"torch + numpy + safetensors required")
class FileInputs(unittest.TestCase):
    def test_split_and_no_premature_questions(self):
        for name in ("fit","dev"):
            a,b,c = forms(name)
            self.assertEqual(len(set(a+b+c)),len(a+b+c))
        with self.assertRaises(ValueError):
            forms("test")
        index = {x:i for i,x in enumerate(sum(forms("fit"),()))}
        desk = Desks.course(1117,64)
        self.assertEqual(desk.indices(index).shape,(3,64))
        with self.assertRaises(KeyError):
            Desks.dev(788,4).indices(index)

    def test_objective_reaches_initial_state_and_no_query_leak(self):
        torch.manual_seed(221)
        items = Desks.dev(917,8)
        model = Cell(2,5,8)
        a,b,c = torch.randn(3,16,2,5,requires_grad=True).unbind(0)
        one = model.first(a)
        two = model.later(one,b)
        result = model.choose(two,c)
        other = model.choose(two,-c)
        self.assertTrue(torch.equal(result.word,other.word))
        self.assertTrue(torch.equal(result.forecast,other.forecast))
        self.assertFalse(torch.equal(result.action,other.action))
        grad = torch.autograd.grad(objective(result,items.labels),(one,a,b,c))
        self.assertTrue(all(t.isfinite().all() and t.abs().sum()>0 for t in grad))
        self.assertEqual(matches(result,items.labels).shape,(16,4))
        self.assertEqual(assess(result._make(t.detach() for t in result),items.labels,
                                items.conditions)["active"],6)

    def test_training_archive_does_not_substitute_for_another_split(self):
        import json
        with TemporaryDirectory() as d:
            path = Path(d)/"tiny"
            lines = sum(forms("fit"),())
            config = dict(material=fingerprint(lines),split="fit",program=file_id(file_cues.__file__),
                          scene=file_id(file_scene.__file__))
            save_file({"data":torch.zeros(len(lines),3,4)},str(path),
                      metadata={"configuration":json.dumps(config)})
            self.assertEqual(read(path,"fit")[0].shape,(len(lines),3,4))
            with self.assertRaises(ValueError):
                read(path,"dev")
