from match import *
@torch.no_grad()
def main():
    w,x=sample(46700000,64)
    raw=dict(words=w)
    rows=[]
    with np.load('bind_train.npz') as a:
        center=torch.tensor(a['center'])
        proj=torch.tensor(a['proj'])
    for i,j in [(0,1),(0,2),(1,2)]:
        order=[0,0,0];order[i]=0;order[j]=1;order[3-i-j]=2
        base=x[:,order].clone()
        for kind in ['unique','repeat']:
            t=base.clone()
            if kind=='repeat':t[:,i,:3]=t[:,j,:3]
            f=extract('pre',t)
            q=torch.stack([t[:,j,:3,:6],t[:,3-i-j,:3,:6],x[:,3,:3,:6]],1).reshape(-1,3,18)
            assert torch.equal(q[::2],q[1::2])
            y=t[:,:,3:6,:6].reshape(-1,3,18)
            for seed in (11,23,47):
                m=Reader()
                with np.load(f'head{seed}.npz') as a:m.load_state_dict({k:torch.tensor(a[k]) for k in m.state_dict()})
                z=m(f,q,center,proj)
                slots=((f-center)@proj).reshape(-1,3,36)
                attn=(m.q(2*q-1)@m.k(slots[:,:,:18]).transpose(1,2)/32**.5).softmax(-1)
                torch.testing.assert_close(z,attn@slots[:,:,18:])
                k=f'{i}{j}_{kind}_{seed}'
                raw[k]=z.numpy()
                raw[k+'_a']=attn.numpy()
                correct=((z>0)[:,:,None,:]==y[:,None]).all(-1).numpy()
                ok=correct[:,0,j]
                rows.append(dict(layout=f'L{i}{j}',case=kind,seed=seed,latest=ok.mean(),both=(ok[::2]&ok[1::2]).mean(),obsolete=correct[:,0,i].mean(),stable=correct[:,1,3-i-j].mean(),false_binding=correct[:,2].any(1).mean(),absent_max=attn[:,2].max(1).values.mean().item(),new_mass=attn[:,0,j].mean().item()))
            meter()
    save('revision.csv',rows);np.savez_compressed('revision.npz',**raw);meter()
if __name__=='__main__':main()
