from compare import *
for name in ('mpmath','click','attrs'):
    t=np.load(f'out/{name}.npz')
    y=t['y']
    for k in ['delta_query','random_query','rec_query','rec_idle','ff_query','ff_idle','gru_query']:
        z=np.stack([np.load(f'out/{name}_{s}_{k}.npz')['4' if k.startswith(('rec','ff')) else '0'] for s in seeds])
        known=(y!=4)
        ok=z[...,:4].argmax(-1)==y
        print(name,k,'known forced',ok[:,known].mean(),'reject',(z.argmax(-1)==4)[:,known].mean())
