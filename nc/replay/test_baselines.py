import json,subprocess,sys,unittest
from pathlib import Path
import numpy as np
import torch
from data import *
from core import NeuralCore,load_core,encode_history,analytical_macs
class TestP0(unittest.TestCase):
    def test_codec_public_distinguishes_slots(self):
        a="ax";b=next(f"b{i}" for i in range(100) if bucket(f"b{i}")!=bucket(a))
        self.assertFalse(np.array_equal(encode("set",a,value=1),encode("set",b,value=1)))
        self.assertFalse(np.array_equal(encode("set",a,value=1),encode("set",a,value=2)))
        self.assertFalse(np.array_equal(encode("link",a,b),encode("link",b,a)))
        self.assertFalse(np.array_equal(encode("follow",a,hops=1),encode("follow",a,hops=2)))
        self.assertFalse(np.array_equal(encode("set",a,value=1),encode("correct",a,value=1)))
    def test_source_disjoint(self):
        train=dataset("train",8,18); val=dataset("valid",8,18); test=dataset("test",8,18,True)
        sets=[{c.history.source for c in dl} for dl in (train,val,test)]
        self.assertFalse(any(sets[i]&sets[j] for i,j in [(0,1),(0,2),(1,2)]))
        self.assertNotIn(TRANSFER,[c.history.family for c in train+val])
        self.assertFalse(set(RULE_SPLITS["train"])&set(RULE_SPLITS["test"]))
    def test_query_sampling_does_not_modify_history(self):
        h,t=history(179,"test","delay")
        initial=np.stack(h.events).copy()
        for seed in (1,2,3): _=score_query(h,t,seed)
        np.testing.assert_array_equal(initial,np.stack(h.events))
    def test_core_load_closed_imports(self):
        result=subprocess.run([sys.executable,"-c","import core,sys;assert 'data' not in sys.modules"],check=False)
        self.assertEqual(result.returncode,0)
    def test_weights_and_state(self):
        p=Path("results/gru-s11.npz");m=load_core(p);h,_=history(14,"test","delay")
        with torch.no_grad():
            s=m.initialize(seed=11)
            for e in h.events:s=m.observe(s,e)
            q=encode("state", "unknown")
            arr=m.checkpoint(s)
            self.assertEqual(sum(a.nbytes for a in arr.values()),256)
            np.testing.assert_array_equal(m.readout(m.restore(arr),q),m.readout(s,q))
            with self.assertRaises(ValueError):m.restore({"h":np.full((1,64),np.nan,dtype=np.float32)})
            self.assertFalse(np.array_equal(s["h"].numpy(),m.advance(s,4,4)["h"].numpy()))
            np.testing.assert_array_equal(s["h"].numpy(),m.advance(s,4,0)["h"].numpy())
    def test_eval_intervention(self):
        from supplemental import irrelevant_features
        h,t=history(14,"test","dynamic")
        before=np.stack(h.events)
        extra=np.stack(irrelevant_features(h,32))
        used=set(np.flatnonzero(before[:,9:17].sum(0)+before[:,17:25].sum(0)))
        extra_names=set(np.flatnonzero(extra[:,9:17].sum(0)))
        self.assertFalse(used&extra_names)
    def test_mac_match(self):
        g=NeuralCore("gru",64,64);ff=NeuralCore("gru_ff4",64,804)
        self.assertLess(abs(analytical_macs(g,18,4)-analytical_macs(ff,18,0))/analytical_macs(g,18,4),.01)
    def test_main_manifest_complete(self):
        for kind in ("gru","lstm","static","stateless","gru_ff4"):
            for seed in (11,23,47):
                r=json.loads(Path(f"results/{kind}-s{seed}.json").read_text())
                self.assertEqual(r["results"]["aggregate"]["ticks4"]["n"],512)
                self.assertTrue(r["results"]["checkpoint_roundtrip_exact"])
                self.assertEqual(len(r["results"]["by_family"]),4)
if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()
