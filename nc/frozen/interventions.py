from evaluate import *
@torch.no_grad()
def probe(m):
    i,v,q=cases(8104,4,64)
    rows={}
    for j in range(0,len(i),16):
        x=features(i[j:j+16],v[j:j+16])
        s=m.encode(x)
        c=m.checkpoint(s)
        h=features(q[j:j+16])
        ix=torch.arange(len(x))^1
        fresh=m.init(len(x))
        def read(name,t,lock=False):
            y=m.answer(t,h,lock)
            rows.setdefault(name,[]).append(y.numpy())
            return y
        y=read('full',s)
        torch.testing.assert_close(m.answer(s,h.flip(1)).flip(1),y)
        torch.testing.assert_close(m.answer(s,h[:,:1]),y[:,:1],atol=1e-4,rtol=1e-4)
        read('no_history',fresh)
        read('zero',tuple(torch.zeros_like(a) for a in s))
        read('freeze_after_one',m.encode(x[:,:1]))
        read('lock_history_ltm',m.encode(x,lock=True))
        read('lock_query_ltm',s,True)
        for name,fields in [('all',range(6)),('stm',[1]),('ltm',[2]),('rest',[0,3,4,5]),('sync',[5])]:
            read('swap_'+name,tuple(t[ix] if p in fields else t for p,t in enumerate(s)))
            read('reset_'+name,tuple(fresh[p] if p in fields else t for p,t in enumerate(s)))
        for key,t in m.checkpoint(s).items():np.testing.assert_array_equal(t,c[key])
    return {k:np.concatenate(v) for k,v in rows.items()}
if __name__=='__main__':
    for k in sys.argv[1:]:
        for seed in seeds:
            np.savez_compressed('dev/probe'+k+str(seed)+'.npz',**probe(load(k,seed)))
            print(k,seed,cost(),flush=True)
