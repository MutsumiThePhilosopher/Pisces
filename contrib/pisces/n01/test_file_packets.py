from pathlib import Path
from tempfile import TemporaryDirectory
import importlib.util
import unittest

enabled = all(importlib.util.find_spec(k) for k in ("torch","numpy","safetensors"))
if enabled:
    from safetensors.torch import load_file,save_file
    import torch

    from .file_packets import build,stored,shift,execute,group,handoff,bootstrap
    from .file_cell import Cell,Choice,Desks
    from .file_turn import process,valid
    from torch.nn import functional as F


@unittest.skipUnless(enabled,"torch + numpy + safetensors required")
class Handoff(unittest.TestCase):
    def test_swap_is_local_and_inversion_independent_of_role(self):
        with TemporaryDirectory() as d:
            folder = Path(d)/"trial"
            with self.assertRaises(ValueError):
                build(folder,"test",731,4)
            build(folder,"dev",731,12)
            info,(scenes,kinds,orders) = stored(folder)
            first = torch.tensor(orders[0],dtype=torch.float32)[:,None]
            save_file({"m0.main":first},str(folder/"one"))
            handoff(folder,folder/"one",folder/"two",1)
            inputs = load_file(str(folder/"two"))
            valid(inputs,["m0"],["main","swap_prior"],len(scenes))
            self.assertEqual(inputs["m0.main"].flatten().tolist(),orders[1])
            self.assertEqual(inputs["m0.swap_prior"].flatten().tolist(),[i^1 for i in orders[1]])
            with self.assertRaises(ValueError):
                shift(first,[0]*len(first),orders[2])
            (folder/"cue0.json").write_text("[]")
            with self.assertRaises(ValueError):
                stored(folder)

    def test_cold_turn_matches_forward_and_executed_choice(self):
        torch.manual_seed(310)
        with TemporaryDirectory() as d:
            folder = Path(d)/"trial"
            build(folder,"dev",31,8)
            _,(cases,kinds,orders) = stored(folder)
        inputs = torch.randn(3,16,3,7)
        cell = Cell(3,7,16)
        first = process(cell,0,inputs[0],{})
        later = process(cell,1,inputs[1],dict(**first,swap_prior=first["main"][torch.arange(16)^1]))
        values = process(cell,2,inputs[2],later)
        restored = group({"m0."+k:v[orders[2]] for k,v in values.items()},orders[2])
        for y,z in zip(restored["m0.main"],cell(*inputs),strict=True):
            self.assertTrue(torch.equal(y,z))
        labels = Desks.record(cases,kinds).labels
        perfect = Choice(F.one_hot(labels.word,4).float(),2*labels.forecast-1,
                         F.one_hot(labels.action,3).float())
        result,ok = execute(cases,perfect,kinds)
        self.assertEqual(result["paired"],[6]*4)
        self.assertEqual(result["failed"],0)
        self.assertEqual(result["readable"]+result["waited"],16)
        self.assertEqual(bootstrap(ok,[False]*8,kinds)["interval"],[1.,1.])

    def test_inputs_reject_extra_or_bad_data(self):
        v = torch.randn(2,8)
        with self.assertRaises(ValueError):
            valid({"m0.main":v,"m0.past":v},["m0"],["main"],2)
        with self.assertRaises(ValueError):
            valid({"m0.main":v*float("nan")},["m0"],["main"],2)
        with self.assertRaises(ValueError):
            group({"m0.main.word":v},[0,1])
