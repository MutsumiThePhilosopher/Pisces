"""P0 stages schema.py as its sole trusted dependency; use exact frozen neural source."""
from closed import *
import tempfile
with tempfile.TemporaryDirectory() as tmp:
    d=Path(tmp)
    (d/'schema.py').write_bytes(Path('neural.py').read_bytes())
    src=Path('unit.py').read_text().replace('from neural import Model, load_core','from schema import Model, load_core as original').replace('src=load_core(path)','src=original(path)')
    (d/'core.py').write_text(src+'\nload_core=load_unit\n')
    for seed in [101,203,307]:
        for side in [0,1]:
            s=ResearchSession(core_path=d/'core.py',model_path=f'weights/delta{seed}.npz',mode='N-closed',scope='unit',max_state_bytes=512,query_width=13,classes=5).initialize()
            s.prepare_closed()
            i,v,h,_=make(987654,1,1)
            for x in features(i,v)[side].numpy():s.observe(x)
            def callback():
                col=int(np.random.default_rng(733).integers(4))
                return features(h[0,col:col+1])[0].numpy()
            r=s.closed_readout(callback)
            assert r['query_after_seal'] and r['result']['state_sha_after']==digest(s.checkpoint()['payload']['numeric'])
            z=r['result']['logits']
            q=callback()
            j=q[:4].argmax()*4+q[4:8].argmax()
            batch=np.load(f'unit/unit{seed}-987654.npz')['logits'][side,j]
            single=s.core.readout(s.state,q)
            reread=s.core.answer(s.state,queries(1)).detach().numpy()[0,j]
            np.testing.assert_array_equal(z,single)
            err=float(np.max(np.abs(batch-z)))
            print('batch',seed,side,'PASS' if err<=1e-5 else 'FAIL',err,'single_exact',True,'multiQ_delta',float(np.max(abs(single-reread))))
            assert int(np.argmax(z))==int(replay(i,v)[side,j])
            with gzip.open(f'unit/seal{seed}-{side}.json.gz','wt') as f:json.dump(dict(report=r,snapshot=s.checkpoint(),q=q.tolist()),f)
            print(seed,side,j,np.argmax(z),flush=True)
print(resource.getrusage(0),resource.getrusage(-1))
