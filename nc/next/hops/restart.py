from test_hops import *
import subprocess,io
def pack(**kw):
    f=io.BytesIO();np.savez(f,**kw);return f.getvalue()
@torch.no_grad()
def check():
    worlds=examples(29001100,64,'test')
    x=torch.tensor(np.array([h.events for h,t in worlds]))
    out={}
    for phase in ['idle','query']:
        for seed in seeds:
            core=source(seed)
            net=restore(seed,1,phase,'rec')
            m=encode_history(core,x)['h']
            if phase=='query':
                q,y=questions(worlds,39001100)
                h=net.fuse(m,q[:,1])
            else:h=m
            mid=net.evolve(m,h,2)
            packet=dict(m=m.numpy(),h=mid.numpy(),ticks=2,scope='p0-'+phase,hash=hashlib.sha256(Path(f'weights/{seed}_1_{phase}_rec.npz').read_bytes()).hexdigest())
            blob=pack(**packet)
            start=time.perf_counter()
            result=subprocess.run([sys.executable,'resume_child.py',str(seed),phase],input=blob,capture_output=True,check=True,timeout=30)
            seconds=time.perf_counter()-start
            final=torch.tensor(np.load(io.BytesIO(result.stdout),allow_pickle=False))
            assert torch.equal(final,net.evolve(m,h,4))
            if phase=='idle':
                q,y=questions(worlds,39001100)
                z=net.head(net.fuse(final,q[:,1]))
            else:z=net.head(final)
            assert torch.equal(z,net(m,q[:,1],4))
            out[phase+str(seed)]=z.numpy()
            before=encode_history(core,x[:,:17])['h']
            partial=net.evolve(before,before if phase=='idle' else net.fuse(before,q[:,1]),2)
            after=core.observe({'h':before},x[:,17])['h']
            assert torch.equal(m,after)
            stale=net(before,q[:,1],4)
            assert torch.equal(z,net(after,q[:,1],4))
            out['old'+phase+str(seed)]=stale.numpy()
            print(phase,seed,'payload',len(blob),'seconds',seconds,'flip',(z.argmax(-1)!=stale.argmax(-1)).float().mean().item(),flush=True)
            from resume_child import advance
            for fault in [dict(scope='wrong'),dict(hash='bad'),dict(m=np.full_like(packet['m'],np.nan))]:
                try:advance(seed,phase,pack(**{**packet,**fault}))
                except ValueError:continue
                raise AssertionError('accepted invalid state')
    np.savez_compressed('restart.npz',**out,y=y[:,1].numpy())
    print(usage(),resource.getrusage(-1))
check()
