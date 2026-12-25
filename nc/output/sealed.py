from predict import *
import tempfile,gzip,json,sys
sys.path.insert(0,'../../contrib/pisces-h01/experiments/h05/harness')
from harness import ResearchSession
from codec import digest
def main():
    Path('reads').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        path=Path(temp)/'core.py'
        path.write_text(Path('model.py').read_text().replace('torch.set_num_interop_threads(1)','')+'\n'+Path('bridge.py').read_text())
        p=Path(temp)/'model.npz'
        def new():
            return ResearchSession(core_path=path,model_path=p,mode='N-closed',scope='oss',max_state_bytes=512,query_width=322,classes=32).initialize()
        for kind in ['rec','recidle']:
            for seed in seeds:
                m=read_model(kind,seed)
                np.savez(p,idle=int(kind=='recidle'),**{k:v.numpy() for k,v in m.state_dict().items()})
                s=new();s.prepare_closed();created=time.time_ns()
                x=events(source(np.load('inputs.npz'),'equiv',seed),np.array([[0,1]]))[0]
                for u in x:s.observe(np.pad(u.numpy(),(0,256)))
                base=s.checkpoint()
                s.advance(2,2);mid=s.checkpoint()
                s.restore_verified(mid).advance(2,2)
                alt=new().restore_verified(base).advance(16,4)
                snap=s.checkpoint()
                assert digest(snap['payload']['numeric'])==digest(alt.checkpoint()['payload']['numeric'])
                def question():return queries(1)[0,0].numpy().copy()
                tr=s.closed_readout(question)
                assert tr['query_after_seal'] and tr['sealed']['sealed_wall_ns']<=created
                assert tr['result']['state_sha_after']==digest(snap['payload']['numeric'])
                z=np.array(tr['result']['logits'])
                ref=s.core.readout(s.state,question())
                batch=np.load(f'out/equiv_{kind}_{seed}.npz')['sample']
                with gzip.open(f'reads/{kind}_{seed}.json.gz','wt') as f:json.dump(dict(trace=tr,created=created,ref=ref.tolist(),batch=batch.tolist(),snap=snap),f)
                print(kind,seed,abs(z-ref).max(),abs(z-batch).max(),np.array_equal(decision(torch.tensor(z)),decision(torch.tensor(batch))),flush=True)
    print(sum(resource.getrusage(j).ru_utime+resource.getrusage(j).ru_stime for j in [0,-1]),max(resource.getrusage(j).ru_maxrss for j in [0,-1]))
if __name__=='__main__':main()
