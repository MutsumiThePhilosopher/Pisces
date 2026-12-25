from evaluate_key import *
from support_sealed import ResearchSession,code,state_digest
import gzip,tempfile
def stage(path,p):
    path.write_text(code().split('class Candidate')[0]+(out/'adapter.py').read_text())
    with np.load('bind_train.npz') as orig,np.load(out/'fit.npz') as fitdata,np.load('pos11.npz') as a,np.load('local11.npz') as b:
        np.savez(p,mu_k=fitdata['mixed_mu'],mu_v=orig['center'],keys=fitdata['mixed_proj'].reshape(-1,3,36)[:,:,:18].reshape(-1,54),values=orig['proj'].reshape(-1,3,36)[:,:,18:].reshape(-1,54),**{k:a[k] for k in a if k!='curve'},**{k:b[k] for k in b if k!='curve'},**{'w.'+k:v.numpy() for k,v in Frozen(weights(200000)).w.items()})
def main():
    (out/'reads').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'core.py'
        p=Path(tmp)/'model.npz'
        stage(path,p)
        for n in (3,8):
            for side in (0,1):
                for j in range(4):
                    h=ResearchSession(core_path=path,model_path=p,mode='N-closed',scope='nc1',max_state_bytes=43424,query_width=18,classes=19).initialize()
                    h.prepare_closed()
                    generated=time.time_ns()
                    w,x,l=prepare(json.loads((out/'reveal.json').read_text())['seed'],64,True)
                    for a in torch.cat([x[side,3:3+n],x[side,:3]]).reshape(-1,7):h.observe(np.pad(a.numpy(),(0,11)))
                    snap=h.checkpoint()
                    def question():
                        q,_,_=test_questions(x,l,n)
                        return q[side,j].numpy().copy()
                    tr=h.closed_readout(question)
                    assert tr['sealed']['sealed_wall_ns']<=generated and tr['query_after_seal']
                    assert tr['result']['state_sha_after']==state_digest(snap['payload']['numeric'])
                    z=np.asarray(tr['result']['logits'])
                    ref=h.core.readout(h.state,question())
                    np.testing.assert_allclose(z,ref,atol=1e-5,rtol=0)
                    with np.load(out/f'p{n}.npz') as f:
                        assert np.array_equal(f['q'][side,j],question())
                        batch=f['keys11s'][side,j]
                        logits=np.r_[f['keys11'][side,j],batch] if j<3 else np.array([batch])
                    gap=max(abs(z[-len(logits):]-logits))
                    parity=(z[-1]>=0)==(batch>=0) and (j==3 or np.array_equal(z[:18]>0,logits[:18]>0))
                    with gzip.open(out/f'reads/{n}-{side}-{j}.json.gz','wt') as stream:
                        json.dump(dict(trace=tr,snapshot=snap,generated=generated,q=question().tolist(),ref=ref.tolist(),batch=logits.tolist()),stream)
                    print(n,side,j,gap,parity,len(tr['result']['reads']),flush=True)
    print(json.dumps(dict(cpu=sum(resource.getrusage(j).ru_utime+resource.getrusage(j).ru_stime for j in [0,-1]),rssKiB=max(resource.getrusage(j).ru_maxrss for j in [0,-1]))))
if __name__=='__main__':main()
