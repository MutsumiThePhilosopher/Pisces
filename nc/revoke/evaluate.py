from cases import *
from reader import Revoke
def load(arm,seed):
    with np.load(here/f'{arm}.npz') as f:
        mu=torch.tensor(f['center']);proj=torch.tensor(f['proj'])
    head=Revoke()
    with np.load(here/f'{arm}{seed}.npz') as a:head.load_state_dict({k:torch.tensor(a[k]) for k in head.state_dict()})
    head.requires_grad_(False).eval()
    def reader(ff,q):return head(((ff-mu)@proj).reshape(-1,3,37),q)
    return reader
def seednum():
    assert sha(here/'reveal.json')==(here/'COMMITMENT').read_text().strip()
    return json.loads((here/'reveal.json').read_text())['seed']
if __name__=='__main__':
    seed=seednum()
    w,_,paths=make(seed,128)
    for path in [here/'dev.npz',here/'train_inputs.npz','support.npz','update.npz','bind_train.npz','bind_eval.npz']:
        assert not set(map(tuple,w[:,:4]))&set(map(tuple,np.load(path)['words'][:,:4]))
    readers=oldread()
    for arm in ('visible','masked'):
        for s in (11,23,47):readers[arm+str(s)]=load(arm,s)
    predictions(seed,128,readers,['real','blind'],'test.npz')
