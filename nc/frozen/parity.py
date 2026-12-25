from common import *
torch.manual_seed(710523)
X=[];Y=[]
for _ in range(2048):
 n=int(torch.randint(2,7,()))
 v=torch.bernoulli(torch.full((n,3,6),.5))
 j=int(torch.randint(n-1,()))
 x=torch.zeros(26,7);x[:3*n,:6]=v.flatten(0,1);x[18]=1;x[19:22,:6]=v[j];x[22]=1
 y=torch.zeros(26,6);y[-3:]=v[j+1]
 X.append(x);Y.append(y)
x,y=map(torch.stack,(X,Y))
assert hashlib.sha256(x.numpy().tobytes()+y.numpy().tobytes()).hexdigest()=='fe6b923cd1677ea21637670a623fc4d1be611d8aaf6a04c44c4f163a0884c3b8'
m=Frozen(weights(200000))
start=time.monotonic()
logits=[]
with torch.no_grad():
 for batch in x.split(32):
    s=m.init(len(batch))
    row=[]
    for j,t in enumerate(batch.unbind(1)):
        s=m.tick(s,t)
        if j>=23:row.append(m.linear('output_proj',s[-1]))
    logits.append(torch.stack(row,1))
z=torch.cat(logits).numpy()
r=np.load(src/'dev-memory-200000.npz',allow_pickle=False)
np.testing.assert_array_equal(z>0,r['logits']>0)
np.savez_compressed('cpu_parity.npz',logits=z)
print(json.dumps(dict(same=int(((z>0)==(r['logits']>0)).sum()),exact=int(((z>0)==r['target']).all((1,2)).sum()),error=float(abs(z-r['logits']).max()),wall=time.monotonic()-start,**cost())))
