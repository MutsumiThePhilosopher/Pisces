import time,json,resource
from neural import *
torch.manual_seed(730)
torch.set_num_threads(1)
for k in KINDS:
    m=Model(k)
    opt=torch.optim.Adam(m.parameters(),lr=.003)
    for b,l in [(16,8),(64,32)]:
        x=torch.randn(b,l,13)
        q=torch.randn(b,8,13)
        for i in range(13):
            if i==3: start=time.perf_counter()
            opt.zero_grad()
            m.answer(m.encode(x),q).square().mean().backward()
            opt.step()
        dt=(time.perf_counter()-start)/10
        a=m.initialize()
        d={}
        for key,f in [('observe',lambda:m.observe(a,x[0,0].numpy())),('identity',lambda:m.advance(a,1,1)),('read',lambda:m.readout(a,q[0,0].numpy()))]:
            times=[]
            for i in range(210):
                t=time.perf_counter_ns()
                f()
                times.append(time.perf_counter_ns()-t)
            d[key]=np.percentile(times[10:],[50,95,99]).tolist()
        print(json.dumps(dict(kind=k,b=b,l=l,step_s=dt,world_s=b/dt,ns=d,params=sum(p.numel() for p in m.parameters()),rssKiB=resource.getrusage(0).ru_maxrss,cpu=time.process_time())))
