from common import *
torch.manual_seed(420)
m=Frozen(weights(200000))
assert sum(t.numel()*t.element_size() for t in m.init(1))==43424
print('params',sum(p.numel() for p in m.parameters()),'fixed',digest(m),flush=True)
for b,l in [(8,4),(16,8),(32,16)]:
    elapsed=[]
    for trial in range(5):
        x=torch.randn(b,l,13,requires_grad=True)
        m.zero_grad()
        t=time.perf_counter()
        h=m.encode(x)
        z=m.answer(h,torch.randn(b,4,13))
        z.square().mean().backward()
        elapsed.append(time.perf_counter()-t)
    print(json.dumps(dict(b=b,l=l,step=float(np.median(elapsed[1:])),first=x.grad[:,0].norm().item(),**cost())),flush=True)
with torch.no_grad():
    for fn in [lambda:m.tick(m.init(1),torch.zeros(1,7)),lambda:m.observe(m.init(1),np.zeros(13,'f')),lambda:m.readout(m.init(1),np.zeros(13,'f'))]:
        d=[]
        for _ in range(110):
            t=time.perf_counter();fn();d.append(time.perf_counter()-t)
        print('p50/95/99 sec',np.percentile(d[10:],[50,95,99]),cost())
