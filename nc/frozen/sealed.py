from evaluate import *
import tempfile,gzip
sys.path.insert(0,'../../contrib/pisces-h01/experiments/h05/harness')
from harness import ResearchSession
from codec import digest as state_digest
Path('reads').mkdir(exist_ok=True)
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)/'model.npz'
    for seed in seeds:
        m=load('pre',seed)
        saved(m,p)
        for side in (0,1):
            h=ResearchSession(core_path='core.py',model_path=p,mode='N-closed',scope='nc1',max_state_bytes=43424,query_width=13,classes=5).initialize()
            h.prepare_closed()
            generated=time.time_ns()
            i,v,_=cases(8104,4,64)
            for x in features(i,v)[side].numpy():h.observe(x)
            snap=h.checkpoint()
            def question():
                j=int(np.random.default_rng(9467).integers(4))
                return features(i[side,j:j+1])[0].numpy()
            tr=h.closed_readout(question)
            assert tr['sealed']['sealed_wall_ns']<=generated and tr['query_after_seal']
            assert tr['result']['state_sha_after']==state_digest(snap['payload']['numeric'])
            z=tr['result']['logits']
            ref=h.core.readout(h.state,question())
            np.testing.assert_allclose(z,ref,atol=1e-5,rtol=0)
            with gzip.open(f'reads/{seed}-{side}.json.gz','wt') as f:json.dump(dict(trace=tr,snapshot=snap,generated=generated,q=question().tolist(),ref=ref.tolist()),f)
            print(seed,side,max(abs(ref-z)),tr['peak_rss_kib'],len(tr['result']['reads']),flush=True)
print(resource.getrusage(0),resource.getrusage(-1))
