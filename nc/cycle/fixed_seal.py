from fixed_eval import *
import gzip,tempfile
sys.path.insert(0,'../../contrib/pisces-h01/experiments/h05/harness')
from harness import ResearchSession
from codec import digest
Path('reads2').mkdir(exist_ok=True)
with tempfile.TemporaryDirectory() as d:
    path=Path(d)/'core.py';model=Path(d)/'model.npz'
    src=Path('../next/binding')
    for arm in ['T','U']:
        path.write_text((src/'model.py').read_text()+'\n'+(src/'bridge.py').read_text().replace("Bind('delta','rec')","Bind('delta','ff')" if arm=='U' else "Bind('delta','rec')"))
        for seed in SEEDS:
            np.savez(model,**{n:p.numpy() for n,p in get(arm,seed).state_dict().items()})
            for split,length in [('a',18),('b',32)]:
                for j in (0,1):
                    s=ResearchSession(core_path=path,model_path=model,mode='N-closed',scope='ring',max_state_bytes=1024,query_width=41,classes=4).initialize()
                    s.prepare_closed()
                    at=time.time_ns()
                    number=json.loads(Path("second.json").read_text())['seed_'+split]
                    h,_=data.history(number,'test','relation',length)
                    x=np.stack(h.events)
                    rng=np.random.default_rng([number,8801])
                    other=alternative(x,rng)
                    for a in [x,other][j]:s.observe(a)
                    before=s.checkpoint()
                    requested=[]
                    def reveal():
                        order=rng.permutation(sorted(cycle(x)))
                        requested.append(queries(order[None])[0,0])
                        return requested[0]
                    trace=s.closed_readout(reveal)
                    assert trace['query_after_seal'] and trace['sealed']['sealed_wall_ns']<=at
                    assert trace['result']['state_sha_after']==digest(before['payload']['numeric'])
                    z=trace['result']['logits']
                    ref=s.core.readout(s.state,requested[0])
                    np.testing.assert_allclose(z,ref,atol=1e-5,rtol=0)
                    batch=np.load(f'out2/{split}_{arm}_{seed}.npz')['4'][j,0]
                    print(arm,seed,split,j,max(abs(z-batch)),np.argmax(z)==np.argmax(batch),len(trace['result']['reads']),flush=True)
                    with gzip.open(f'reads2/{arm}-{seed}-{split}-{j}.json.gz','wt') as f:json.dump(dict(trace=trace,snapshot=before,at=at,q=requested[0].tolist(),batch=batch.tolist(),ref=ref.tolist()),f)
print(resource.getrusage(0),resource.getrusage(-1))
