from evaluate import *
import tempfile,gzip,subprocess
sys.path.insert(0,'../../contrib/pisces-h01/experiments/h05/harness')
from harness import ResearchSession
from codec import digest
def session(path,model):
    return ResearchSession(core_path=path,model_path=model,mode='N-closed',scope='oss',max_state_bytes=2048,query_width=1028,classes=5).initialize()
def run():
    Path('reads').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'core.py';model=Path(d)/'model.npz'
        path.write_text(Path('../next/engine.py').read_text()+'\n'+Path('../next/bridge.py').read_text())
        for phase in ('idle','query'):
            for seed in seeds:
                m,w=restore('rec',phase,seed)
                np.savez(model,query=int(phase=='query'),w=w.numpy(),**{k:t.numpy() for k,t in m.state_dict().items()})
                for p in range(1):
                    s=session(path,model)
                    s.prepare_closed()
                    generated=time.time_ns()
                    name,groups,ids,donor,x=matched('both')
                    for j,row in enumerate(x[0]):s.observe(np.concatenate([row.numpy(),np.eye(4,dtype='f')[j]]))
                    if phase=='idle':
                        base=s.checkpoint()
                        s.advance(2,2)
                        mid=s.checkpoint()
                        s.restore_verified(mid).advance(2,2)
                        full=session(path,model).restore_verified(base).advance(4,4)
                        assert digest(s.checkpoint()['payload']['numeric'])==digest(full.checkpoint()['payload']['numeric'])
                    snap=s.checkpoint()
                    def question():
                        q,qi,y=reveal(name,groups,ids,84365)
                        return np.pad(q[0,0].numpy(),(0,4))
                    trace=s.closed_readout(question)
                    assert trace['query_after_seal'] and trace['sealed']['sealed_wall_ns']<=generated
                    assert trace['result']['state_sha_after']==digest(snap['payload']['numeric'])
                    logits=trace['result']['logits']
                    np.testing.assert_allclose(s.core.readout(s.state,question()),logits,atol=1e-5,rtol=0)
                    ref=np.load(f'out/{name}_{seed}_rec_{phase}.npz')['4'][0,0]
                    err=max(abs(logits-ref))
                    with gzip.open(f'reads/{name}_{seed}_{phase}.json.gz','wt') as f:json.dump(dict(trace=trace,snapshot=snap,ref=ref.tolist(),generated=generated),f)
                    print(name,seed,phase,err,np.argmax(ref)==np.argmax(logits),trace['peak_rss_kib'],flush=True)
    print(resource.getrusage(0),resource.getrusage(-1))
run()
print(sum(resource.getrusage(j).ru_utime+resource.getrusage(j).ru_stime for j in [0,-1]),max(resource.getrusage(j).ru_maxrss for j in [0,-1]))
