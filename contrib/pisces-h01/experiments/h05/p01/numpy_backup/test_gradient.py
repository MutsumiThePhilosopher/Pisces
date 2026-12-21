import numpy as np
from numpy_backup.matrix import Matrix
from p01_schema import EVENT_DIM as E,QUERY_DIM as Q,NCLASS as C
def check():
 rng=np.random.default_rng(42);m=Matrix(11,4,4);x=rng.normal(size=(2,3,E)).astype(np.float32);q=rng.normal(size=(2,3,Q)).astype(np.float32);y=rng.integers(C,size=(2,3))
 def objective():
  M,tr=m.encode(x,True);return m.loss_grad(x,M,tr,q,y)
 loss,g,acc=objective();delta=[]
 for k in m.p:
  for i in [tuple(0 for _ in m.p[k].shape),tuple(v-1 for v in m.p[k].shape)]:
   old=m.p[k][i];eps=.001;m.p[k][i]=old+eps;lp=objective()[0];m.p[k][i]=old-eps;lm=objective()[0];m.p[k][i]=old
   finite=(lp-lm)/(2*eps);error=abs(finite-float(g[k][i]));delta.append(error);assert error<.0015,(k,finite,g[k][i],error)
 print('finite-difference gradient, max absolute error',max(delta),'params',sum(x.size for x in m.p.values()))
if __name__=='__main__':check()
