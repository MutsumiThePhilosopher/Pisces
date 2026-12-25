from evaluator import *
import gzip,tempfile
sys.path.insert(0,'../../../contrib/pisces-h01/experiments/h05/harness')
from harness import ResearchSession
from codec import digest
Path('reads').mkdir(exist_ok=True)
with tempfile.TemporaryDirectory() as d:
    path=Path(d)/'core.py';model=Path(d)/'model.npz'
    path.write_text(Path('model.py').read_text()+'\n'+Path('bridge.py').read_text())
    for seed in seeds:
        np.savez(model,**{n:p.numpy() for n,p in load('delta','rec',seed).state_dict().items()})
        for j in (0,1):
            s=ResearchSession(core_path=path,model_path=model,mode='N-closed',scope='p0_relation',max_state_bytes=1024,query_width=41,classes=4).initialize()
            s.prepare_closed()
            at=time.time_ns()
            h,t=data.history(16200000+j,'test','relation',18)
            for a in h.events:s.observe(a)
            before=s.checkpoint()
            def reveal():
                return data.score_query(replace(h,family='twohop'),t,17200000+4*j).query
            trace=s.closed_readout(reveal)
            assert trace['query_after_seal'] and trace['sealed']['sealed_wall_ns']<=at
            assert trace['result']['state_sha_after']==digest(before['payload']['numeric'])
            z=trace['result']['logits']
            ref=s.core.readout(s.state,reveal())
            np.testing.assert_allclose(z,ref,atol=1e-5,rtol=0)
            batch=np.load(f'out/original_delta_rec_{seed}.npz')['4'][j,0]
            print(seed,j,max(abs(z-batch)),np.argmax(z)==np.argmax(batch),len(trace['result']['reads']),flush=True)
            with gzip.open(f'reads/{seed}-{j}.json.gz','wt') as f:json.dump(dict(trace=trace,snapshot=before,at=at,batch=batch.tolist()),f)
print(resource.getrusage(0),resource.getrusage(-1))
