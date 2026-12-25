import numpy as np
d=np.load('timing.npz')
for seed in (581,582,583):
    for kind in ('early','gap','late'):
        z=d[f'200000_{kind}_{seed}']>0
        value=d[str(seed)][16+d['v']]
        print(seed,kind,'zero',(~z).all((2,3)).mean(),'distance_zero',z.sum((2,3)).mean(),'distance_target',(z!=value).sum((2,3)).mean())
