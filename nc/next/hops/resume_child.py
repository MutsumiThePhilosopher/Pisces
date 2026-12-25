import hashlib,sys,io,numpy as np,torch
from pathlib import Path
from network import Think
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def advance(seed,phase,packet):
    path=Path(f'weights/{seed}_1_{phase}_rec.npz')
    with np.load(io.BytesIO(packet),allow_pickle=False) as d:
        if set(d.files)!={'m','h','ticks','scope','hash'} or d['ticks'].item()!=2 or d['scope'].item()!='p0-'+phase or d['hash'].item()!=digest(path):raise ValueError('binding')
        for name,shape in [('m',(64,64)),('h',(64,64) if phase=='idle' else (64,4,64))]:
            if d[name].dtype!=np.float32 or d[name].shape!=shape or not np.isfinite(d[name]).all():raise ValueError('tensor')
        m,h=[torch.tensor(d[n]) for n in ['m','h']]
    net=Think(phase,'rec').requires_grad_(False)
    with np.load(path) as f:net.load_state_dict({k:torch.tensor(f[k]) for k in net.state_dict()})
    return net.evolve(m,h,2,2).numpy()
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    seed,phase=sys.argv[1:]
    assert seed in ('11','23','47') and phase in ('query','idle')
    a=advance(seed,phase,sys.stdin.buffer.read())
    o=io.BytesIO()
    np.save(o,a,allow_pickle=False)
    sys.stdout.buffer.write(o.getvalue())
