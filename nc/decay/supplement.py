from stats import *
f=np.load('bind_eval.npz')
def calc(tag):
    zz=np.stack([f['base_'+tag+('' if tag=='native' else str(s))] for s in (11,23,47)])
    a=((zz>0)==f['values']).all(-1)
    return (a[:,::2]&a[:,1::2]).mean(-1)
b=calc('read')
for k,c in [('native',calc('native')),('wrong',(calc('wrong1s')+calc('wrong2s'))/2),('random',calc('random'))]:
    d=b-c
    print(k,d.mean(1),np.percentile(d.mean(0)[np.random.default_rng(710).integers(128,size=(10000,128))].mean(1),[2.5,97.5]))
f=np.load('confirm.npz')
gold=np.repeat(f['words'][:,[1,3]],2,0)
gold[1::2]=gold[1::2,::-1]
def pair(k):
    p=(f['new_'+k]>0)@(2**np.arange(18))
    ok=p==gold
    return (ok[::2]&ok[1::2]).mean(1)
print('PS-other block sensitivity',(pair('PS')-pair('other')).reshape(4,16).mean(1))
