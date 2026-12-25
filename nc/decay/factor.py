from read import *
from itertools import product
# F: post and STM. B: LTM. A: alpha beta sync.
def replace(s,start,key):
    if key=='sync':return (*s[:-1],start[-1])
    return tuple(start[j] if g in key else t for j,(g,t) in enumerate(zip('FFBAAA',s)))
def evaluate(m,w,x,keys,full):
    n=len(x)
    start=m.init(n)
    pref=run(m,start,x[:,2:])
    encoded=run(m,pref,x[:,:2])
    clean=run(m,start,x[:,:2])
    after=run(m,clean,x[:,2:]) if full else None
    out={};rows=[]
    def record(stage,key,s):
        z=ask(m,s,x[:,:2,:3])
        assert np.isfinite(z).all()
        out[stage+'_'+key]=z
        rows.append(dict(stage=stage,reset=key,**score(z,x)))
    if full:
        for a,b in [(encoded,state(32,0)),(after,state(0,32)),(clean,state(0,0))]:
            assert all(torch.equal(t,u) for t,u in zip(a,b))
    for key in keys:
        record('write',key,run(m,replace(pref,start,key),x[:,:2]))
        record('read',key,replace(encoded,start,key))
        if full:
            record('late',key,replace(after,start,key))
            record('short',key,replace(clean,start,key))
        print(key,flush=True);meter()
    if full:
        np.testing.assert_array_equal(out['write_FBA'],out['short_keep'])
        np.testing.assert_array_equal(out['read_keep'],out['write_keep'])
        for stage in ['write','short','late','read']:np.testing.assert_array_equal(out[stage+'_sync'],out[stage+'_keep'])
        assert rows[0]['exact']==score(np.load('position.npz')['p32_0'],x)['exact']
    out['words']=w
    return rows,out
if __name__=='__main__':
    m=Frozen(weights(200000))
    with torch.no_grad():
        rows,out=evaluate(m,*sample(46300000,16),['keep','F','B','A','FB','FA','BA','FBA','sync'],True)
    save('factor.csv',rows)
    np.savez('factor.npz',**out)
    meter()
