from pathlib import Path
import sys,tempfile,unittest,time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from harness import ResearchSession
from codec import digest

class ClosedTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.dir=Path(self.tmp.name)
        self.core=Path(__file__).with_name('fixture_core.py')
        self.model=self.dir/'weights.npz'
        np.savez(self.model,w=np.roll(np.eye(4,dtype=np.float32),1,axis=1))
        self.sessions=[]
    def tearDown(self):
        for s in self.sessions:s.close()
        self.tmp.cleanup()
    def get(self,mode='N-closed',scope='fixture',max_active=96,core=None,model=None,max_state=16):
        s=ResearchSession(core_path=core or self.core,model_path=model or self.model,mode=mode,
            scope=scope,max_state_bytes=max_state,max_active_bytes=max_active,event_width=4,query_width=4,classes=4).initialize()
        self.sessions.append(s);return s
    def altered(self,old,new):
        p=self.dir/(str(len(self.sessions))+'-fixture.py');p.write_text(self.core.read_text().replace(old,new));return p
    def test_question_ticks_separate_from_idle_and_zero_readout(self):
        x=np.array([1,0,0,0],np.float32); q=x*2
        s=self.get();s.prepare_closed(query_ticks=2,idle_ticks=1,idle_elapsed=2)
        history_start=time.time_ns();s.observe(x,event_seq=1)
        report=s.closed_readout(lambda:q)
        self.assertTrue(report['query_after_seal']);self.assertLessEqual(report['sealed']['sealed_wall_ns'],history_start)
        self.assertEqual(report['result']['logits'],[2.,2.,2.,1.])
        self.assertEqual(report['result']['think_calls'],2)
        self.assertEqual(report['result']['query_hash_changed_ticks'],2)
        self.assertEqual(report['result']['active_upper_bytes'],96)
        self.assertTrue(report['result']['persistent_unchanged'])
        self.assertFalse(report['sealed']['idle_before_sha']==report['sealed']['idle_after_sha'])
        self.assertEqual(report['sealed']['probes']['native_open']['errno'],1)
        self.assertEqual(report['sealed']['probes']['native_socket']['errno'],1)
        self.assertEqual(report['sealed']['probes']['native_dup_stdin']['errno'],1)
        s0=self.get();s0.prepare_closed(query_ticks=0);s0.observe(x,event_seq=1)
        r=s0.closed_readout(lambda:q)
        self.assertEqual(r['result']['logits'],[3.,0.,0.,0.])
    def test_repeated_and_bad_events_are_transactionally_rejected(self):
        s=self.get();x=np.ones(4,np.float32)
        with self.assertRaises(RuntimeError):s.observe(x,event_seq=1)
        s.prepare_closed();s.observe(x,event_seq=1);a=s.checkpoint()
        for seq,z in [(1,x),(3,x),(2,x*np.nan)]:
            with self.assertRaises(ValueError):s.observe(z,event_seq=seq)
            self.assertEqual(s.checkpoint(),a)
        s.feedback(x,event_seq=2);self.assertEqual(s.watermark,2)
        with self.assertRaises(ValueError):s.feedback(x,event_seq=2)
    def test_tampering_schema_scope_model_profile_nonfinite_and_watermark(self):
        s=self.get('H-mixed');s.observe(np.ones(4,np.float32),event_seq=1);snap=s.checkpoint()
        dest=self.get('H-mixed')
        dest.restore_verified(snap,expected_watermark=1)
        with self.assertRaises(ValueError):dest.restore_verified(snap,expected_watermark=2)
        other=self.get('H-mixed',scope='other')
        with self.assertRaises(ValueError):other.restore_verified(snap)
        model=self.dir/'other.npz';np.savez(model,w=np.eye(4,dtype=np.float32))
        other=self.get('H-mixed',model=model)
        with self.assertRaises(ValueError):other.restore_verified(snap)
        different=self.altered('return work[\'r\'].copy()','return work[\'r\'].copy()+0')
        other=self.get('H-mixed',core=different)
        with self.assertRaises(ValueError):other.restore_verified(snap)
        import copy,base64
        for field,value in [('schema','unknown'),('watermark',-1),('profile_sha256','1'*64)]:
            bad=copy.deepcopy(snap);bad['payload'][field]=value;bad['sha256']=digest(bad['payload'])
            with self.assertRaises(ValueError):dest.restore_verified(bad)
        bad=copy.deepcopy(snap);bad['payload']['watermark']=2
        with self.assertRaises(ValueError):dest.restore_verified(bad)
        bad=copy.deepcopy(snap);bad['payload']['numeric']['arrays']['h']['data']=base64.b64encode(np.full(4,np.nan,dtype=np.float32).tobytes()).decode()
        bad['sha256']=digest(bad['payload'])
        with self.assertRaises(ValueError):dest.restore_verified(bad)
    def test_capacity_and_query_mutation(self):
        s=self.get(max_active=95);s.prepare_closed();s.observe(np.ones(4,np.float32),event_seq=1)
        with self.assertRaisesRegex(RuntimeError,'byte budget exceeded after logits'):s.closed_readout(lambda:np.ones(4,np.float32))
        core=self.altered("r=work['r']","work['persistent']['h'][0]+=1; r=work['r']")
        s=self.get(core=core);s.prepare_closed(query_ticks=1)
        with self.assertRaisesRegex(RuntimeError,'mutated protected persistent'):s.closed_readout(lambda:np.ones(4,np.float32))
    def test_sealed_file_read_and_bootstrap_history_rejected(self):
        core=self.altered("return work['r'].copy()","return np.frombuffer(open('/proc/self/maps','rb').read(),dtype=np.uint8)")
        s=self.get(core=core);s.prepare_closed()
        with self.assertRaisesRegex(RuntimeError,'sealed_query PermissionError'):s.closed_readout(lambda:np.ones(4,np.float32))
        secret=self.dir/'history.txt';secret.write_text('synthetic secret')
        core=self.altered("self.w=f['w'].copy()", "self.w=f['w'].copy()"+chr(10)+"        with open("+repr(str(secret))+",'rb') as fd:self.secret=fd.read()")
        s=self.get(core=core)
        with self.assertRaisesRegex(RuntimeError,'unapproved bootstrap path'):s.prepare_closed()
    def test_independent_workers_contamination_canary(self):
        # A, B, A interleaving. Fresh child and state for every question.
        results=[]
        for v in (1.,3.,1.):
            s=self.get();s.prepare_closed(query_ticks=1)
            s.observe(np.full(4,v,np.float32),event_seq=1)
            results.append(s.closed_readout(lambda:np.zeros(4,np.float32))['result']['logits'])
        self.assertEqual(results[0],results[2]);self.assertNotEqual(results[0],results[1])
    def test_worker_itself_rejects_bad_checkpoint_before_question(self):
        import copy
        for field,value in [('scope','other'),('profile_sha256','a'*64),('schema','incorrect')]:
            s=self.get();s.prepare_closed();snap=copy.deepcopy(s.checkpoint())
            snap['payload'][field]=value;snap['sha256']=digest(snap['payload'])
            # Intentionally bypass parent's validation only within synthetic negative test.
            s.channel._send({'snapshot':snap})
            with self.assertRaisesRegex(RuntimeError,'sealed_restore ValueError'):s.channel._receive()
    def test_unexported_live_fields_rejected(self):
        core=self.altered("'r':(state['h']+q).astype(np.float32)","'r':(state['h']+q).astype(np.float32),'hidden':np.ones(3,np.float32)")
        s=self.get(core=core);s.prepare_closed()
        with self.assertRaisesRegex(RuntimeError,'query exporter omitted'):s.closed_readout(lambda:np.ones(4,np.float32))
        core=self.altered("return {'h':arrays['h'].copy()}","return {'h':arrays['h'].copy(),'hidden':np.ones(3,np.float32)}")
        s=self.get(core=core,max_state=32);s.prepare_closed();called=[]
        with self.assertRaisesRegex(RuntimeError,'checkpoint omitted live persistent'):
            s.closed_readout(lambda:called.append(True) or np.ones(4,np.float32))
        self.assertEqual(called,[])  # restore rejected before actual current question exists
    def test_nonfinite_query_and_nonfinite_model_update(self):
        s=self.get();s.prepare_closed()
        with self.assertRaises(ValueError):s.closed_readout(lambda:np.full(4,np.nan,np.float32))
        core=self.altered("(state['h']+x).astype(np.float32)","np.full(4,np.nan,dtype=np.float32)")
        s=self.get(core=core);s.prepare_closed();old=s.checkpoint()
        with self.assertRaises(ValueError):s.observe(np.ones(4,np.float32),event_seq=1)
        self.assertEqual(s.checkpoint(),old)
if __name__=='__main__':unittest.main()
