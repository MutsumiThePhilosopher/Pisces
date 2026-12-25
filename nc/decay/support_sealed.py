from lib import *
import gzip,tempfile
sys.path.insert(0,'../../contrib/pisces-h01/experiments/h05/harness')
from harness import ResearchSession
from codec import digest as state_digest
def code():
    return '\n'.join([Path('../frozen/core.py').read_text().split('def load_core')[0],Path('head.py').read_text(),'class Update'+Path('update.py').read_text().split('class Update')[1].split('def data')[0],'class Presence'+Path('support.py').read_text().split('class Presence')[1].split('def previous')[0],Path('support_adapter.py').read_text()])
def stage(p):
    with np.load('bind_train.npz') as t,np.load('pos11.npz') as a,np.load('local11.npz') as b:
        np.savez(p,center=t['center'],proj=t['proj'],**{k:a[k] for k in a if k!='curve'},**{k:b[k] for k in b if k!='curve'},**{'w.'+k:v.numpy() for k,v in Frozen(weights(200000)).w.items()})
def main():
    Path('support_reads').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'core.py'
        path.write_text(code())
        p=Path(tmp)/'model.npz'
        stage(p)
        for side in (0,1):
            for which in range(4):
                h=ResearchSession(core_path=path,model_path=p,mode='N-closed',scope='nc1',max_state_bytes=43424,query_width=18,classes=19).initialize()
                h.prepare_closed()
                generated=time.time_ns()
                w,x=sample(json.loads(Path('support_reveal.json').read_text())['seed'],256)
                row=x[side,:3].clone()
                row[0,:3]=row[1,:3]
                for a in row.reshape(-1,7):h.observe(np.pad(a.numpy(),(0,11)))
                snap=h.checkpoint()
                index=[]
                def question():
                    q=row[1,:3,:6].reshape(18).numpy().copy()
                    b=row[2,:3,:6].reshape(18).numpy()
                    if which==0:index.append(0);return q
                    if which==1:index.append(1);return b.copy()
                    if which==2:index.append(3);return x[side,3,:3,:6].reshape(18).numpy().copy()
                    for i in range(18):
                        alt=q.copy();alt[i]=1-q[i]
                        if not np.array_equal(alt,b):index.append(i+4);return alt
                tr=h.closed_readout(question)
                assert tr['sealed']['sealed_wall_ns']<=generated and tr['query_after_seal']
                assert tr['result']['state_sha_after']==state_digest(snap['payload']['numeric'])
                z=np.asarray(tr['result']['logits'])
                ref=h.core.readout(h.state,question())
                np.testing.assert_allclose(z,ref,atol=1e-5,rtol=0)
                with np.load('support.npz') as f:
                    assert np.array_equal(w[0],f['words'][0])
                    batch=f['local11'][side,index[0]]
                    refval=f['vals11'][side,which] if which<2 else None
                gap=abs(batch-z[-1])
                if refval is not None:gap=max(gap,max(abs(refval-z[:18])))
                with gzip.open(f'support_reads/{side}-{which}.json.gz','wt') as f:json.dump(dict(trace=tr,snapshot=snap,generated=generated,q=question().tolist(),ref=ref.tolist(),batch_support=float(batch),batch_gap=gap),f)
                print(side,which,max(abs(ref-z)),gap,z[-1]>=0,len(tr['result']['reads']),flush=True)
    print(json.dumps(dict(cpu=sum(resource.getrusage(j).ru_utime+resource.getrusage(j).ru_stime for j in [0,-1]),rssKiB=max(resource.getrusage(j).ru_maxrss for j in [0,-1]))))
if __name__=='__main__':main()
