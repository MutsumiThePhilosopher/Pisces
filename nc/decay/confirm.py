from lib import *
def main():
    assert sha('reveal.json')==Path('COMMITMENT').read_text().strip()
    seed=json.loads(Path('reveal.json').read_text())['seed']
    w,x=sample(seed,64)
    assert not set(map(tuple,w))&set(map(tuple,np.load('words.npy')))
    m=Frozen(weights(200000))
    out={}
    for i in range(0,len(x),32):
        t=x[i:i+32]
        start=m.init(32)
        pref=run(m,start,t[:,2:])
        assert all(torch.equal(a[::2],a[1::2]) for a in pref)
        for k in ['keep','P','S','PS','B','all','postwrite','other']:
            s=tuple((v.roll(2,0) if k=='other' and j<2 else u if g in k or k=='all' else v.clone()) for j,(g,u,v) in enumerate(zip('PSBAAA',start,pref)))
            if k=='keep':assert all(torch.equal(a,b) for a,b in zip(s,pref))
            a=run(m,s,t[:,:2])
            if k=='postwrite':a=(*start[:2],*a[2:])
            if k=='all' and i==0:
                assert all(torch.equal(b,c) for b,c in zip(a,run(m,m.init(32),t[:,:2])))
            for name,st,targets in [('old0',s,t[:,-2:]),('old2',a,t[:,-2:]),('new',a,t[:,:2])]:
                snap=tuple(v.clone() for v in st)
                z=ask(m,st,targets[:,:,:3])
                assert all(torch.equal(b,c) for b,c in zip(st,snap)) and np.isfinite(z).all()
                out.setdefault(name+'_'+k,[]).append(z)
        meter()
    np.savez('confirm.npz',words=w,**{k:np.concatenate(v) for k,v in out.items()})
    meter()
if __name__=='__main__':
    with torch.no_grad():main()
