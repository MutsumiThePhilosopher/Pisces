import sys
sys.path[:0]=["../next/binding","../replay"]
import common
sys.path.insert(0,".")
from train import *
# Execute prior training function without its CLI, redirect files to a fresh local directory.
import importlib.util
spec=importlib.util.spec_from_file_location("prior_train","../next/binding/train.py")
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
x,q,y,links=trainset()
w,b=old.make(4096,12000000,'train')
u,v=old.questions(w,40451000)
assert torch.equal(x,b) and torch.equal(q,u) and torch.equal(y,v)
print('data exact',torch.__version__,torch.backends.cpu.get_cpu_capability(),usage(),flush=True)
for seed in SEEDS:
    for read in ('rec','ff'):
        old.run('delta',read,seed,x,q,y)
        p=f'weights/delta_{read}_{seed}.npz'
        with np.load(p) as d,np.load('../next/binding/'+p) as ref:
            diff=np.where((d['curve']!=ref['curve']).any(1))[0]
            print('changed rows',len(diff),'first zero-based',diff[:1],'max abs step1 metric',np.max(abs(d['curve'][0]-ref['curve'][0])),'exact',all(np.array_equal(d[k],ref[k]) for k in d if k!='curve'),usage(),flush=True)
