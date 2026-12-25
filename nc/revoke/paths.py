from evaluate import *
from itertools import product
@torch.no_grad()
def main():
    w,rev,h=make(seednum(),128)
    d=np.load(here/'test.npz')
    q=torch.tensor(d['q'])
    with np.load(here/'visible.npz') as a:mu,proj=torch.tensor(a['center']),torch.tensor(a['proj'])
    def slots(f):return ((f-mu)@proj).reshape(-1,3,37)
    models={}
    for seed in [11,23,47]:
        m=Revoke()
        with np.load(here/f'visible{seed}.npz') as a:m.load_state_dict({k:torch.tensor(a[k]) for k in m.state_dict()})
        models[seed]=m
    rows=[];raw={}
    for stage in ['w','c','f','g']:
        for j in [0,1]:
            branch=stage+str(j)
            parent,event=h[branch]
            events=torch.cat([h['pre'][1][:,1:],h[parent][1],event],1)
            orig=slots(torch.tensor(d[branch+'_F']))
            ref=slots(extract('pre',events))
            a=orig.split([18,18,1],2)
            b=ref.split([18,18,1],2)
            wanted=w[:,9]
            target=j if stage in 'wc' else 1-j
            other=1-target
            for key in product((0,1),repeat=3):
                x=torch.cat([b[i] if flag else a[i] for i,flag in enumerate(key)],2)
                tag=''.join(map(str,key))
                values=(x[:,:,18:36].numpy()>0)@(2**np.arange(18))
                for seed,m in models.items():
                    z=m(x,q[:,:2]).numpy()
                    raw[branch+'_'+tag+'_'+str(seed)]=z
                    if tag=='000':
                        original=d[f'real_{branch}_visible{seed}'][:,:2]
                        assert np.array_equal(z>0,original>0)
                    v=(z[:,:,:18]>0)@(2**np.arange(18))
                    accept=z[:,:,18]>=0
                    hit=v[:,target]==wanted
                    others=~accept[:,other] if stage in 'fg' else ((v[:,other]==w[:,2*other+1])&accept[:,other])
                    for pos in [0,1]:
                        ix=(rev==j) if pos==0 else (rev!=j)
                        def avg(a):return a[ix].mean()
                        rows.append(dict(stage=stage,target_side=j,reset_pos=pos,exchange='x'+tag,seed=seed,latest_slot=avg(values[:,1 if stage=='g' else 2]==wanted),raw=avg(hit),accept=avg(accept[:,target]),exact=avg(hit&accept[:,target]),other=avg(others),both_tasks=avg(others&hit&accept[:,target]),old_other_any=avg((values==w[:,2*other+1,None]).any(1))))
        meter()
    np.savez_compressed(here/'paths.npz',**raw)
    save(here/'paths.csv',rows);meter()
if __name__=='__main__':main()
