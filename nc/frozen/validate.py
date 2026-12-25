from evaluate import *
import ast
@torch.no_grad()
def check():
    for seed in seeds:
        m=load('pre',seed)
        i,v,q=cases(8104,4,64)
        x=features(i,v)
        s=m.encode(x[:1])
        mid=m.restore(m.checkpoint(m.encode(x[:1,:2])))
        other=m.encode(x[:1,2:],mid)
        for a,b in zip(s,other):
            torch.testing.assert_close(a,b,atol=1e-5,rtol=1e-5)
        for k in FIELDS:
            for mistake in ('nan','shape','type','missing'):
                d=m.checkpoint(s)
                if mistake=='nan':d[k].flat[0]=np.nan
                if mistake=='shape':d[k]=d[k].flatten()
                if mistake=='type':d[k]=d[k].astype(float)
                if mistake=='missing':del d[k]
                try:m.restore(d)
                except ValueError:continue
                raise AssertionError(k)
        ex=m.answer(s,features(q[:1]))
        ref=np.load(f'dev/pre{seed}k4.npz')['z'][0]
        print(seed,'batch error',abs(ex.numpy()[0]-ref).max(),'state',sum(a.numel()*4 for a in s),cost())
        np.testing.assert_allclose(ex.numpy()[0],ref,atol=1e-4,rtol=1e-4)
        assert np.array_equal(ex.argmax(-1).numpy()[0],ref.argmax(-1))
    a=ast.parse(Path('core.py').read_text())
    print(json.dumps({f.name:[ast.unparse(c.func) for c in ast.walk(f) if isinstance(c,ast.Call)] for f in ast.walk(a) if isinstance(f,ast.FunctionDef)}))
check()
