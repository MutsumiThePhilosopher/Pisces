from evaluate import *
def pairs(w,d):
    out={}
    for k in 'wcfg':
        def score(j):
            tgt=j if k in 'wc' else 1-j
            y=d[k+str(j)]
            a=y[:,tgt]==w[:,9]
            b=y[:,1-tgt]==(w[:,2*(1-tgt)+1] if k in 'wc' else -1)
            return a,b,a&b
        a,b,joint=np.stack([score(j) for j in [0,1]],-1)
        out.update({k:a,k+'other':b,k+'joint':joint,k+'pair':joint.all(1)})
    for k,which in [('rz',0),('stable',1),('D',3),('near',4)]:
        def check(j):
            y=d['r'+str(j)]
            if which==0:return (y[:,j]==-1)&(d['z'+str(j)][:,j]==0)
            if which==1:return y[:,1-j]==w[:,2*(1-j)+1]
            return y[:,which]==-1
        out[k]=np.stack([check(j) for j in [0,1]],1)
    return out
@torch.no_grad()
def main():
    assert sha(here/'R4reveal.json')==(here/'R4COMMITMENT').read_text().strip()
    seed=json.loads((here/'R4reveal.json').read_text())['seed']
    w,rev,h=make(seed,64)
    assert not (w[:,[1,3,9,11]]==0).any()
    def canonical(data):return {tuple(sorted((tuple(row[:2]),tuple(row[2:4])))) for row in data}
    for p in ('test','dev','train_inputs'):
        assert not canonical(w)&canonical(np.load(here/(p+'.npz'))['words'])
    m=Frozen(weights(200000));before=digest(m)
    bank={}
    for name in ('visible','four','mixed'):
        with np.load(here/(name+'.npz')) as f:bank[name]=(torch.tensor(f['center']),torch.tensor(f['proj']))
    seeds=[11,23,47]; heads={}
    for s in seeds:
        model=Revoke()
        with np.load(here/f'visible{s}.npz') as a:model.load_state_dict({k:torch.tensor(a[k]) for k in model.state_dict()})
        heads[s]=model.eval()
    raw=dict(words=w,rev=rev)
    pred={}
    for k,st in states(m,h):
        snap=tuple(a.clone() for a in st)
        q,order=questions(w,seed)
        idx=torch.arange(len(w))[:,None]
        f=fast(st)
        blocks={arm:((f-mu)@matrix).reshape(-1,3,37) for arm,(mu,matrix) in bank.items()}
        for group,sl in [('K',slice(18)),('V',slice(18,36)),('op',slice(36,37))]:
            a=blocks['visible'].clone();a[:,:,sl]=blocks['four'][:,:,sl];blocks[group]=a
        for arm,x in blocks.items():
            for s,head in heads.items():
                z=head(x,q[idx,order])[idx,order.argsort(1)].numpy()
                assert np.isfinite(z).all()
                key=arm+str(s)
                decision=np.where(z[...,18]>=0,(z[...,:18]>0)@(2**np.arange(18)),-1).astype('i')
                pred.setdefault(key,{})[k]=decision
                raw[key+'_'+k]=decision
                if arm in ('visible','four'):raw[key+'_'+k+'_z']=z[:,:2]
        assert all(torch.equal(a,b) for a,b in zip(st,snap))
    assert digest(m)==before
    np.savez_compressed(here/'transfer.npz',**raw,q=q.numpy(),order=order)
    rows=[];gains=[]
    for name,d in pred.items():
        rec=pairs(w,d)
        row={k:v.mean() for k,v in rec.items()}
        for pos in [0,1]:
            for k in ['w','wother','wjoint','rz']:
                row[k+str(pos)]=rec[k][np.arange(64),rev^pos].mean()
        rows.append(dict(model=name,**row))
    for s in seeds:
        gains.append(np.diff([pairs(w,pred[arm+str(s)])['w'].mean(1) for arm in ['visible','four']],axis=0)[0])
    a=np.array(gains)
    draws=np.random.default_rng(48110000).integers(64,size=(10000,64))
    print(a.mean(1),np.quantile(a.mean(0)[draws].mean(1),[.0125,.9875]))
    save(here/'transfer.csv',rows);meter()
if __name__=='__main__':main()
