from evaluate import *
from unittest.mock import patch
orig=F.scaled_dot_product_attention
def gate(kind):
    def forward(q,k,v):
        mask=torch.zeros(43,43)
        if kind=='ls':mask[33:,1:33]=-torch.inf
        if kind=='sl':mask[1:33,33:]=-torch.inf
        return orig(q,k,v,attn_mask=mask)
    return patch.object(F,'scaled_dot_product_attention',forward)
@torch.no_grad()
def test(seed):
    m=load('pre',seed)
    i,v,q=cases(8104,4,64)
    x=features(i[:32],v[:32])
    s=m.encode(x)
    h=features(q[:32])
    out={'full':m.answer(s,h).numpy()}
    for kind in ('empty','ls','sl'):
        with gate(kind):
            t=m.encode(x)
            out['query_'+kind]=m.answer(s,h).numpy()
        out['history_'+kind]=m.answer(t,h).numpy()
    for name in ['history_empty','query_empty']:
        np.testing.assert_allclose(out[name],out['full'],atol=1e-4,rtol=1e-4)
    np.savez_compressed(f'block{seed}.npz',**out)
    return out
a=[test(seed) for seed in seeds]
g=np.load('dev/k4.npz')['gold'][:32]
for k in a[0]:
    y=np.stack([d[k].argmax(-1) for d in a])
    ref=np.stack([d['full'].argmax(-1) for d in a])
    print(k,'exact',(y==g).mean(),'flip',(y!=ref).mean(),'donor',(y==g[np.arange(32)^1]).mean())
print(cost())
