from evaluate import *
from support_sealed import ResearchSession,state_digest
import gzip,tempfile
def stage(path,p):
    path.write_text(Path('../frozen/core.py').read_text().split('def load_core')[0]+(here/'reader.py').read_text()+'\n'+(here/'adapter.py').read_text())
    with np.load(here/'visible.npz') as proj,np.load(here/'visible11.npz') as a:
        np.savez(p,center=proj['center'],proj=proj['proj'],**{k:a[k] for k in a if k!='curve'},**{'w.'+k:v.numpy() for k,v in Frozen(weights(200000)).w.items()})
def main():
    (here/'reads').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'core.py'
        p=Path(tmp)/'model.npz'
        stage(path,p)
        for branch in ['r0','z0','w0','f0']:
            for j in [0,1,3]:
                h=ResearchSession(core_path=path,model_path=p,mode='N-closed',scope='nc1',max_state_bytes=43424,query_width=18,classes=19).initialize()
                h.prepare_closed()
                created=time.time_ns()
                w,_,paths=make(seednum(),128)
                k=branch;parts=[]
                while k:
                    k,u=paths[k];parts.append(u[0])
                for a in torch.cat(parts[::-1]).reshape(-1,7):h.observe(np.pad(a.numpy(),(0,11)))
                snap=h.checkpoint()
                def question():return questions(w,seednum())[0][0,j].numpy().copy()
                tr=h.closed_readout(question)
                assert tr['sealed']['sealed_wall_ns']<=created and tr['query_after_seal']
                assert tr['result']['state_sha_after']==state_digest(snap['payload']['numeric'])
                z=np.asarray(tr['result']['logits'])
                ref=h.core.readout(h.state,question())
                np.testing.assert_allclose(z,ref,atol=1e-5,rtol=0)
                with np.load(here/'test.npz') as f:batch=f['real_'+branch+'_visible11'][0,j]
                with gzip.open(here/f'reads/{branch}-{j}.json.gz','wt') as file:
                    json.dump(dict(trace=tr,snapshot=snap,created=created,q=question().tolist(),ref=ref.tolist(),batch=batch.tolist()),file)
                print(branch,j,max(abs(z-ref)),max(abs(z-batch)),np.array_equal(z>0,batch>0),len(tr['result']['reads']),flush=True)
    print(json.dumps(dict(cpu=sum(resource.getrusage(j).ru_utime+resource.getrusage(j).ru_stime for j in [0,-1]),rssKiB=max(resource.getrusage(j).ru_maxrss for j in [0,-1]))))
if __name__=='__main__':main()
