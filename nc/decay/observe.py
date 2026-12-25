from lib import *
@torch.no_grad()
def main():
    m=Frozen(weights(200000))
    w,x=sample(46300000,16)
    np.save('words.npy',w)
    for p in [0,32,8,16,24]:
        stream=torch.cat([x[:,2:2+p],x[:,:2],x[:,2+p:]],1)
        assert torch.equal(stream.sum((1,2)),x.sum((1,2)))
        s=m.init(len(x));j=0
        for d in sorted({0,1,2,4,8,16,24,32,32-p}):
            if d+p>32:break
            t=p+2+d
            s=run(m,s,stream[:,j:t])
            np.savez(f's{p}_{d}.npz',**{k:v.numpy() for k,v in zip(FIELDS,s)})
            j=t
        print(p,flush=True);meter()
if __name__=='__main__':main()
