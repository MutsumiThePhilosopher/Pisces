from common import *
def run(kind,read,seed,x,q,y):
    r=np.random.default_rng(seed+40)
    t=np.random.default_rng(seed+590)
    torch.manual_seed(seed)
    net=Bind(kind,read)
    opt=torch.optim.Adam(net.parameters(),.003)
    rows=[]
    for j in range(1536):
        ids=r.integers(len(x),size=32)
        hops=r.integers(2,size=(32,4))
        idx=ids[:,None],hops,np.arange(4)[None]
        a=x[ids].requires_grad_()
        m=net.encode(a)
        ticks=int(t.choice([0,1,4,8,16])) if read=='rec' else 4
        z=net(m,q[idx],ticks)
        loss=F.cross_entropy(z.transpose(1,2),y[idx],reduction='none')
        opt.zero_grad();loss.mean().backward()
        g=nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
        opt.step()
        rows.append([ticks,g.item(),a.grad[:,0].norm().item(),*loss.detach().mean(1).tolist()])
        if j%512==511:print(kind,read,seed,j+1,np.mean(rows[-1][3:]),cost(),flush=True)
    np.savez_compressed(f'weights/{kind}_{read}_{seed}.npz',curve=np.array(rows,dtype='f'),**{n:a.numpy() for n,a in net.state_dict().items()})
if __name__=='__main__':
    Path('weights').mkdir(exist_ok=True)
    worlds,x=make(4096,12000000,'train')
    q,y=questions(worlds,40451000)
    for kind in sys.argv[1:]:
        for seed in (11,23,47):
            for read in (('rec','ff','direct') if kind=='gru' else ('rec','ff')):run(kind,read,seed,x,q,y)
    print(cost())
