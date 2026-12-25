from bind_eval import *
import gzip,tempfile
sys.path.insert(0,'../../contrib/pisces-h01/experiments/h05/harness')
from harness import ResearchSession
from codec import digest as state_digest
Path('bind_reads').mkdir(exist_ok=True)
with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)/'core.py'
    path.write_text(Path('../frozen/core.py').read_text().split('def load_core')[0]+Path('head.py').read_text()+'\n'+Path('head_adapter.py').read_text())
    p=Path(tmp)/'model.npz'
    with np.load('bind_train.npz') as t,np.load('head11.npz') as a:
        np.savez(p,center=t['center'],proj=t['proj'],**{k:a[k] for k in ['k.weight','q.weight']},**{'w.'+k:v.numpy() for k,v in Frozen(weights(200000)).w.items()})
    for d in (1,):
        for side in (0,1):
            for key in range(3):
                h=ResearchSession(core_path=path,model_path=p,mode='N-closed',scope='nc1',max_state_bytes=43424,query_width=18,classes=18).initialize()
                h.prepare_closed()
                generated=time.time_ns()
                _,x,_=cases(json.loads(Path('bind_reveal.json').read_text())['seed'])
                for a in x[side,:2+d].reshape(-1,7):h.observe(np.pad(a.numpy(),(0,11)))
                snap=h.checkpoint()
                def question():return x[side,key,:3,:6].reshape(18).numpy().copy()
                tr=h.closed_readout(question)
                assert tr['sealed']['sealed_wall_ns']<=generated and tr['query_after_seal']
                assert tr['result']['state_sha_after']==state_digest(snap['payload']['numeric'])
                z=np.asarray(tr['result']['logits'])
                ref=h.core.readout(h.state,question())
                np.testing.assert_allclose(z,ref,atol=1e-5,rtol=0)
                batch=np.load('bind_eval.npz')['base_read11'][side,key]
                with gzip.open(f'bind_reads/{d}-{side}-{key}.json.gz','wt') as f:json.dump(dict(trace=tr,snapshot=snap,generated=generated,q=question().tolist(),ref=ref.tolist(),batch=batch.tolist()),f)
                print(d,side,key,max(abs(ref-z)),max(abs(batch-z)),np.array_equal(z>0,batch>0),len(tr['result']['reads']),flush=True)
print(json.dumps(dict(cpu=sum(resource.getrusage(j).ru_utime+resource.getrusage(j).ru_stime for j in [0,-1]),rssKiB=max(resource.getrusage(j).ru_maxrss for j in [0,-1]))))
