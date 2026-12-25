import sys,time,resource
sys.path.insert(0,'replay')
from core import *
import data
torch.set_num_threads(1)
worlds=[data.history(7140000+i,'test','twohop',18) for i in range(512)]
x=torch.tensor(np.stack([h.events for h,t in worlds]))
z={}
seeds=[11,23,47]
with torch.no_grad():
    for seed in seeds:
        m=load_core(f'replay/results/gru-s{seed}.npz')
        ff=load_core(f'replay/results/gru_ff4-s{seed}.npz')
        s=encode_history(m,x)
        arms={f'{e}_{k}':m.advance(s,e,k) for e in [4,16] for k in [0,1,4,8,16]}
        a=m.advance(s,2,2)
        b=m.advance({'h':torch.tensor(m.checkpoint(a)['h'])},2,2)
        assert torch.equal(b['h'],arms['4_4']['h'])
        r=s
        for _ in range(4):r=m.observe(r,x[:,-1])
        arms.update(repeat=r,freeze=s,clear=m.advance(m.initialize(batch=512),4,4),
                    swap={'h':arms['4_4']['h'].roll(1,0)},cut=m.initialize(batch=512))
        z[seed]=(m,arms,ff,encode_history(ff,x))
    cases=[data.score_query(h,t,8150000+i) for i,(h,t) in enumerate(worlds)]
    _,q,y=data.arrays(cases)
    raw={'x':x.numpy(),'q':q,'y':y}
    for seed,(m,arms,ff,fs) in z.items():
        arms['ff']=fs
        for a,state in arms.items():
            raw[str(seed)+a]=(ff if a=='ff' else m).readout(state,q)
    np.savez_compressed('idle.npz',**raw)
    acc=lambda a:np.stack([raw[str(seed)+a].argmax(-1)==y for seed in seeds]).astype(float)
    for a in arms:print(a,acc(a).mean(1),acc(a).mean())
    idx=np.random.default_rng(965).integers(512,size=(10000,512))
    for a in ['4_0','ff']:
        d=(acc('4_4')-acc(a)).mean(0)
        print('delta',a,d.mean(),np.percentile(d[idx].mean(1),[2.5,97.5]))
    print('mac',analytical_macs(m,18,4),analytical_macs(ff,18,0),time.process_time(),resource.getrusage(0).ru_maxrss)
