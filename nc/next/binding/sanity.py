from evaluator import *
from hashlib import sha256
def checks():
    # Test evaluator without opening registered target worlds.
    w,x=make(64,33050000,'train')
    q,y=questions(w,33200000)
    n=[0,0]
    for j,u in enumerate(x.numpy()):
        a=q[j,1,0].numpy()
        assert oracle(u,a)==y[j,1,0]
        for p,k in enumerate(('value','edge')):
            d=counter(u,a,k)
            if d is not None:
                n[p]+=1
                assert ((u!=d).any(1)).sum()==2 and oracle(d,a)!=oracle(u,a)
                assert np.array_equal(d.sum(0),u.sum(0))
    for kind,r in arches():
        net=Bind(kind,r)
        print(kind,r,sum(t.numel() for t in net.parameters()),sum(t.numel() for name,t in net.named_parameters() if not (r=='direct' and not name.startswith(('gru','direct')))))
    print('changed',n,cost())
checks()
