from predict import *
import json
from data import execute
@torch.no_grad()
def main():
    d=np.load('inputs.npz')
    rows=json.load(open('sources.json'))['rows']
    keep=np.array([0,1,2,4,5])
    pairs,donor=pair_indices(5)
    bp,_=pair_indices(7)
    subset=np.array([bp.tolist().index(v) for v in keep[pairs].tolist()])
    Path('cross').mkdir(exist_ok=True)
    for split,mask in [('train',~d['dev']),('dev',d['dev'])]:
        arms_truth=execute('equiv',[r[0] for r,u in zip(rows,mask) if u])
        prior=d['y'] if split=='train' else np.load('truth.npz')['base']
        assert np.array_equal(prior[keep],arms_truth)
        np.savez_compressed(f'cross/{split}.npz',pairs=pairs,donor=donor,y=arms_truth,groups=d['groups'][mask])
        for seed in seeds:
            o=events(source(d,'base',seed)[keep],pairs)
            a=events(source(d,'equiv',seed),pairs)
            for kind in arms:
                m=read_model(kind,seed)
                t=4 if kind.startswith(('rec','ff')) else 0
                out={}
                for tag in ['OO','OA','AO','AA']:
                    x=torch.stack([src[:,i] for i,src in enumerate([o if s=='O' else a for s in tag])],1)
                    u=m.encode(x)
                    if kind.endswith('idle'):u=m.advance(u,t)
                    v=torch.tensor(d['q'][mask])
                    q=torch.cat([v.repeat_interleave(2,0),torch.eye(2).repeat(len(v),1)],1)[None].expand(len(pairs),-1,-1)
                    h=m.combine(u,q)
                    if not kind.endswith('idle'):h=m.advance(h,t)
                    out[tag]=decision(m.read(h))
                if split=='dev':
                    assert np.array_equal(out['OO'],np.load(f'out/base_{kind}_{seed}.npz')[str(t)][subset])
                    assert np.array_equal(out['AA'],np.load(f'out/equiv_{kind}_{seed}.npz')[str(t)])
                np.savez_compressed(f'cross/{split}_{kind}_{seed}.npz',**out)
            print(split,seed);meter()
if __name__=='__main__':main()
