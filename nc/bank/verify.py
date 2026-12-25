from score import *
import hashlib,json
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha('reveal.json')==Path('COMMITMENT').read_text().strip()
assert all(sha(k)==v['sha256'] for k,v in json.loads(Path('FIT_LOCK.json').read_text()).items())
d=np.load('inputs.npz')
x=d['events']
bits=2**np.arange(18)
w=d['words']
assert (x[:,:,:,6]==0).all() and not x[:,:,6:,:].any()
word=x[:,:,:6,:6].reshape(256,10,2,18)@bits
for i,y in enumerate(word):
    expected=w[i//4,:20].reshape(10,2).copy()
    for j in ([0] if i&2 else [])+([3,8] if i&1 else []):
        expected[j:j+2,1]=expected[j:j+2,1][::-1]
    assert np.array_equal(y,expected)
print('64 factorial groups, all 256 histories verified')
rows=list(csv.DictReader(open('scores.csv')))
for arm in ('11','10','01','00'):
    f=np.load('pred'+arm+'.npz')
    for age in (3,8):
        y=word[:,[0,1,age,age+1],1]
        assert np.array_equal(y,d[f'y{age}']@bits)
        assert np.array_equal(f['all'+str(age)],f['cross'+arm+'_'+str(age)])
        for name in ('all','B','F','native'):
            pred=(f[name+str(age)]>0)@bits
            for role in ['early','new']:
                ok=(pred==y).reshape(64,2,2,4)
                both=ok[:,:,:,0:2].all(1) if role=='early' else ok[:,:,:,2:].all(2)
                r=next(r for r in rows if r['d']==str(age) and r['arm']==arm and r['role']==role and r['model']==name)
                assert both.mean()==float(r['both'])
        if arm=='00':assert not f['B'+str(age)].any()
print('native, all, B, F both scores and crossed identity PASS')
print('max abs and flip rates in additional audit')
result=[]
for arm in ('11','10'):
    f=np.load('pred'+arm+'.npz')
    for age in (3,8):
        for ref in ('native','all'):
            a,b=[f[z+str(age)][:,:2] for z in (ref,'nativeB' if ref=='native' else 'bank')]
            result.append(dict(arm=arm,age=age,model=ref,max_abs_logit_delta=np.abs(a-b).max(),bit_flip=((a>0)!=(b>0)).mean()))
write('max_delta.csv',result)
