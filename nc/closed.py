import sys,json,gzip,time,resource
from pathlib import Path
from paired import *
from neural import KINDS
sys.path.insert(0,'../contrib/pisces-h01/experiments/h05/harness')
from harness import ResearchSession
from codec import digest
def session(name):
    return ResearchSession(core_path='neural.py',model_path=f'weights/{name}.npz',mode='N-closed',scope='nc1',max_state_bytes=512,query_width=13,classes=5).initialize()
def case(name,z,side):
    s=session(name)
    s.prepare_closed()
    generated=time.time_ns()
    i,v,h,_=make(93001+z,z,1)
    for x in features(i,v)[side].numpy():s.observe(x)
    snap=s.checkpoint()
    def current():
        return features(h[0,:1])[0].numpy()
    trace=s.closed_readout(current)
    assert trace['sealed']['sealed_wall_ns']<=generated and trace['query_after_seal']
    assert trace['result']['state_sha_after']==digest(snap['payload']['numeric'])
    ref=s.core.readout(s.state,current())
    np.testing.assert_allclose(trace['result']['logits'],ref,atol=1e-5,rtol=0)
    gold=int(replay(i,v)[side,h[0,0]])
    with gzip.open(f'reads/{name}.{z}.{side}.json.gz','wt') as f:
        json.dump(dict(generated=generated,snapshot=snap,gold=gold,ref=ref.tolist(),trace=trace),f)
    print(name,z,side,gold,int(ref.argmax()),trace['peak_rss_kib'],len(trace['result']['reads']),flush=True)
if __name__=='__main__':
    Path('reads').mkdir(exist_ok=True)
    for k in KINDS:
        for seed in [101,203,307]:
            for z in ([1,0] if k=='delta' and seed==101 else [1]):
                for side in [0,1]:case(k+str(seed),z,side)
    print(resource.getrusage(0),resource.getrusage(-1))
