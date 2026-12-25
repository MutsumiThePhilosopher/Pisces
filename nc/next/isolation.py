from eval_oss import *
for seed in seeds:
    for kind in ['delta','random']:
        m,w=retrieve(kind,'query',seed)
        for table in load('sympy'):
            assert torch.equal(project(table,w),F.normalize(table@w.T)*8)
        for name,g,ids,donor,x in worlds():
            q=reveal(name,g,ids,84365)[0]
            for table in [x,q]:
                torch.testing.assert_close(project(table,w),project(table.flatten(0,1),w).reshape(*table.shape[:2],-1),rtol=1e-5,atol=1e-5)
                torch.testing.assert_close(project(table,w)[:,0],project(table[:,0],w),rtol=1e-5,atol=1e-5)
print('train bit equality and per-event/query projection parity PASS',cost())
