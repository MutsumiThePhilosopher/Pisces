from worlds import *
import csv
def metrics(z,g):
    y=z.argmax(-1);ok=y==g
    changed=g[::2]!=g[1::2]
    both=ok[::2]&ok[1::2]
    flip=y[::2]!=y[1::2]
    return dict(exact=ok.mean(),changed=changed.sum(),active=changed.any(1).sum(),both=both[changed].mean(),unchanged=both[~changed].mean(),flip=flip[changed].mean(),falseflip=flip[~changed].mean())
@torch.no_grad()
def run():
    x,order,labels=paired(34100000)
    g=labels[:,:,-1]
    root=Path('../next/binding')
    archive=dict(x=x,order=order,labels=labels)
    rows=[]
    for seed in SEEDS:
        for kind,read in [('delta','rec'),('delta','ff'),('gru','direct'),('pool','rec'),('edge','rec'),('value','rec')]:
            aux=kind in ('edge','value')
            p=root/f'aux/{kind}{seed}.npz' if aux else root/f'weights/{kind}_{read}_{seed}.npz'
            model=restore(p,'delta' if aux else kind,read)
            s=model.encode(torch.tensor(x))
            z=model(s,torch.tensor(queries(order)),4).numpy()
            archive[f'{kind}_{read}_{seed}']=z
            rows.append(dict(kind=kind,read=read,seed=seed,**metrics(z,g),sha=sha(p)))
    np.savez_compressed('baseline.npz',**archive)
    with open('baseline.csv','w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    print(usage())
if __name__=='__main__':run()
