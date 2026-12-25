from model import *
import time,resource
torch.manual_seed(11)
for kind in ['rec','gru','ff']:
    m=Predict(kind)
    opt=torch.optim.Adam(m.parameters(),.003)
    x=torch.randn(32,2,66);q=torch.randn(32,8,322);y=torch.zeros(32,8,4,dtype=torch.long)
    a=time.process_time()
    for _ in range(32):
        z=m(x,q,4);l=loss(z,y)
        opt.zero_grad();l.backward();opt.step()
    b=time.process_time()
    with torch.no_grad():
        for _ in range(32):m(x,q,4)
    print(kind,(b-a)/32,(time.process_time()-b)/32,sum(p.numel() for p in m.parameters()))
print(time.process_time(),resource.getrusage(0).ru_maxrss)
