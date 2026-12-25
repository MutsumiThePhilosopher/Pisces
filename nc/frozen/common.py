from core import *
from pathlib import Path
import os,hashlib,json,time,resource
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
assert torch.version.cuda is None
src=Path(os.environ['REC'])/'files/pisces-h05-p1g/r1221a'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def weights(step):
    path=src/f'memory-{step}.pt'
    assert sha(path)=={0:'c48fc4dffd188ff8c6603093093d77e9ca29d8df5b9d5e90d82f82dce6e22c11',200000:'cff9b51f276552d2828b4ab0de844a04ce080d13548e8847f4877fd344cf1e83'}[step]
    with torch.serialization.safe_globals([np._core.multiarray._reconstruct,np.dtype,np.ndarray,np.dtypes.UInt32DType]):
        ck=torch.load(path,map_location='cpu',weights_only=True)
    assert ck['step']==step
    return ck['model']
def digest(m):
    h=hashlib.sha256()
    for k,v in sorted(m.w.items()):h.update(k.encode());h.update(v.numpy().tobytes())
    return h.hexdigest()
def saved(m,dest):
    arrays={'a.'+k:v.numpy() for k,v in m.state_dict().items()}
    arrays.update({'w.'+k:v.numpy() for k,v in m.w.items()})
    np.savez(dest,**arrays)
def cost():return dict(cpu=time.process_time(),rssKiB=resource.getrusage(0).ru_maxrss)
