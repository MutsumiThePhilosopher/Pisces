import sys,os
sys.path.insert(0,'../next')
from eval_oss import *
os.chdir('../next')
w,_=embed(11,10)
for kind in ['rec','ff']:
    a=time.process_time()
    m,c=fit(kind,'query',11,w,30)
    b=time.process_time()
    with torch.no_grad():
        for _ in range(30):m(m.encode(torch.ones(32,4,64)),torch.ones(32,5,64),4)
    print(kind,(b-a)/30,(time.process_time()-b)/30,c[-1,2],cost())
