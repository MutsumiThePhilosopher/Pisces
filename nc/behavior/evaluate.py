import sys,os
sys.path.insert(0,'../next')
import eval_oss as base
from eval_oss import *
prior=base.retrieve
def restore(k,p,s):
    here=Path.cwd()
    try:
        os.chdir('../next')
        return prior(k,p,s)
    finally:os.chdir(here)
base.retrieve=restore
def matched(name):
    base.projects=['sympy',name]
    return next(base.worlds())
if __name__=='__main__':
    Path('out').mkdir(exist_ok=True)
    for name in ['prose','call','both','removed']:
        _,groups,ids,donor,x=matched(name)
        for k,ph in models():
            for seed in seeds:
                qi,y=score(name,groups,ids,donor,x,seed,k,ph)
        assert (y!=y[donor]).all()
        np.savez_compressed(f'out/{name}.npz',ids=ids,donor=donor,q=qi,y=y)
        print(name,len(groups),cost(),flush=True)
