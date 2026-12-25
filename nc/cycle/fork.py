from score import save
from fixed_eval import *
@torch.no_grad()
def main():
    rows=[]
    for split in 'ab':
        d=np.load('out2/'+split+'.npz')
        x,o,g=d['x'],d['order'],d['labels'][:,:,-1]
        ix=np.arange(len(x))^1
        diff=g!=g[ix]
        raw={}
        for k in 'TU':
            for s in SEEDS:
                m=get(k,s)
                mem=m.encode(torch.tensor(x))
                h=m.first(mem,m.start(torch.tensor(queries(o))))
                z=np.load(f'out2/{split}_{k}_{s}.npz')['4']
                for j in range(5):
                    frozen=m.head(h).numpy()
                    raw[f"{k}{s}_freeze_{j}"]=frozen.argmax(-1).astype("i1")
                    if j==4:np.testing.assert_allclose(frozen,z,atol=1e-5)
                    for tag,a,b in [('h',mem,h[ix]),('M',mem[ix],h),('joint',mem[ix],h[ix])]:
                        w=m.head(m.advance(a,b,4-j,j)).numpy()
                        if tag=='joint':np.testing.assert_allclose(w,z[ix],atol=1e-5)
                        if j==4 and tag=='M':np.testing.assert_allclose(w,z,atol=1e-5)
                        p=w.argmax(-1)
                        raw[f'{k}{s}_{tag}_{j}']=p.astype('i1')
                        ok=p==g
                        rows.append(dict(split=split,model=k,seed=s,tick=j,swap=tag,donor=(p==g[ix])[diff].mean(),original=ok[diff].mean(),both=(ok&ok[ix])[diff].mean()))
                    if j<4:h=m.advance(mem,h,1,j)
        np.savez_compressed('fork_'+split+'.npz',**raw)
        print(split,usage(),flush=True)
    save('fork.csv',rows)
if __name__=='__main__':main()
