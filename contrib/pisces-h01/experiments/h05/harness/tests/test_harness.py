from pathlib import Path
import json, os, sys, tempfile, unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from harness import ResearchSession, closed_from_snapshot
from codec import pack,unpack,encode_arrays,decode_arrays,digest

class HarnessTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.path=Path(self.tmp.name)
        self.core_path=str(Path(__file__).with_name('synthetic_core.py').resolve())
        self.model_path=str(self.path/'w.npz')
        w=np.roll(np.eye(4,dtype=np.float32),1,axis=1)
        np.savez(self.model_path,w=w)
    def tearDown(self): self.tmp.cleanup()
    def s(self,mode='N-closed',scope='fixture'):
        return ResearchSession(core_path=self.core_path,model_path=self.model_path,mode=mode,scope=scope,query_width=4,classes=4,max_state_bytes=16).initialize()
    def test_true_closed_roundtrip_and_tick(self):
        x=np.array([1,0,0,0],dtype=np.float32); q=np.zeros(4,dtype=np.float32)
        s=self.s(); s.observe(x)
        report=s.closed_readout(lambda:q,ticks=1,elapsed=1)
        self.assertEqual(report['result']['logits'],[0.,1.,0.,0.]);self.assertTrue(report['query_after_seal'])
        self.assertEqual(report['sealed']['state_bytes'],16);self.assertEqual(report['sealed']['watermark'],1)
        self.assertEqual(report['protocol'],['boot','sealed','state','state_ready','query','result'])
        self.assertEqual(report['sealed']['probes']['native_open']['errno'],1)
        self.assertEqual(report['sealed']['probes']['native_socket']['errno'],1)
        self.assertTrue(any(r['phase']=='sealed_probe' and r['path']=='/proc/self/maps' for r in report['result']['reads']))
        with self.assertRaises(RuntimeError):s.observe(x)
        with self.assertRaises(RuntimeError):s.feedback(x)
    def test_scope_and_capacity_fail_closed(self):
        ss=self.s().checkpoint()
        with self.assertRaises(ValueError):self.s(scope='different').restore_verified(ss)
        with self.assertRaises(ValueError):encode_arrays({'h':np.zeros(5,dtype=np.float32)},16)
        with self.assertRaises(ValueError):encode_arrays({'h':np.array([np.nan],dtype=np.float32)},16)
        with self.assertRaises(TypeError):encode_arrays({'h':['secret']},16)
        different=self.s().checkpoint();different['payload']['profile_sha256']='a'*64;different['sha256']=digest(different['payload'])
        with self.assertRaises(ValueError):self.s().restore_verified(different)
        ss['payload']['watermark']=1
        with self.assertRaises(ValueError):self.s().restore_verified(ss)
    def test_hmixed_contract_feedback_and_restore(self):
        x=np.array([1,0,0,0],dtype=np.float32);q=x*0
        a=self.s('H-mixed').observe(x).feedback(x).advance(1,1)
        snap=a.checkpoint(); b=self.s('H-mixed').restore_verified(snap)
        np.testing.assert_array_equal(a.readout(q),b.readout(q))
        with self.assertRaises(RuntimeError):b.closed_readout(lambda:q)
        with self.assertRaises(RuntimeError):self.s().readout(q)
    def test_bootstrap_cannot_read_external_history(self):
        historic=self.path/'forbidden_history.txt';historic.write_text('synthetic answer=3')
        src=Path(self.core_path).read_text().replace("self.w=f['w'].copy()", "self.w=f['w'].copy()\n        with open("+repr(str(historic))+",'rb') as fd: self.leaked=fd.read()")
        p=self.path/'boot_attack.py';p.write_text(src)
        s=ResearchSession(core_path=p,model_path=self.model_path,mode='N-closed',scope='fixture',query_width=4,classes=4,max_state_bytes=16).initialize()
        with self.assertRaisesRegex(RuntimeError,'PermissionError'):
            s.prepare_closed()

    def test_closed_readout_cannot_open_file_even_when_adapter_tries(self):
        # Deliberately dishonest readout is a negative control, not production code.
        source=Path(self.core_path).read_text().replace('return state+q[:4]','return np.frombuffer(open("/proc/self/maps","rb").read(),dtype=np.uint8)')
        p=self.path/'attack_fixture.py';p.write_text(source)
        s=ResearchSession(core_path=p,model_path=self.model_path,mode='N-closed',scope='fixture',query_width=4,classes=4,max_state_bytes=16).initialize()
        with self.assertRaisesRegex(RuntimeError,'sealed_query PermissionError'):
            s.closed_readout(lambda:np.zeros(4,dtype=np.float32))

if __name__=='__main__': unittest.main()
