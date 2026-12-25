"""Evaluator-only OSS smoke. No code supplied by a model is executed."""
import ast,doctest,importlib,importlib.metadata,hashlib,json,re,time,resource
from pathlib import Path
import numpy as np
dist=importlib.metadata.distribution('packaging')
assert dist.version=='26.3'
files={str(f):hashlib.sha256(f.locate().read_bytes()).hexdigest() for f in dist.files if str(f).endswith('.py') or 'LICENSE' in str(f)}
names=['licenses','ranges','specifiers','tags','utils','version']
mods=[importlib.import_module('packaging.'+n) for n in names]
def clean(p):
    tree=ast.parse(Path(p).read_text())
    for n in ast.walk(tree):
        if isinstance(n,(ast.Import,ast.ImportFrom)) or (isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant) and isinstance(n.value.value,str)):
            n.__class__=ast.Pass
    return ast.unparse(tree)
def tok(t):
    return re.findall('[a-zA-Z_][a-zA-Z_0-9]+',t.lower())
def dense(lines,vocab):
    a=np.zeros((len(lines),len(vocab)),dtype='f')
    for r,s in zip(a,lines):
        for w in tok(s):
            if w in vocab:r[vocab[w]]+=1
    return np.log1p(a)
def norm(x):return x/np.maximum(1e-8,np.linalg.norm(x,axis=-1,keepdims=True))
class Run(doctest.DocTestRunner):
    def report_success(self,out,test,ex,got):self.save(test,ex,'ok')
    def report_failure(self,out,test,ex,got):self.save(test,ex,'mismatch')
    def report_unexpected_exception(self,out,test,ex,exc_info):self.save(test,ex,'exception')
    def save(self,test,ex,state):cases.append([a,test.name,ex.source,state])
def scores(pred):
    ok=pred==y
    return [float(ok.mean()),float(np.mean([ok[y==a].mean() for a in range(6)]))]
source=[clean(m.__file__) for m in mods]
vocab={w:j for j,w in enumerate(sorted(set(tok(' '.join(source)))))}
x=norm(dense(source,vocab))
states=[]
for seed in [101,203,307]:
    rng=np.random.default_rng(seed)
    order=rng.permutation(6)
    e=rng.choice(np.array([-1,1],'f'),(len(vocab),512))
    states.append((order,e,norm(x[order]@e)))
cases=[]
for a,m in enumerate(mods):
    run=Run()
    for test in doctest.DocTestFinder().find(m):run.run(test)
q=norm(dense([c[2] for c in cases],vocab))
y=np.array([c[0] for c in cases])
d={'full':q@x.T}
for seed,(order,e,s) in zip([101,203,307],states):
    for name,state in [('normal',s),('swap',np.roll(s,1,0)),('zero',np.zeros_like(s))]:
        logits=norm(q@e)@state.T
        d[name+str(seed)]=logits[:,order.argsort()]+np.arange(6)[::-1][order.argsort()]*1e-12
np.savez_compressed('oss.npz',**d)
res=dict(files=files,names=names,cases=cases,scores={k:scores(v.argmax(1)) for k,v in d.items()},cpu=time.process_time(),rss=resource.getrusage(0).ru_maxrss)
Path('oss.json').write_text(json.dumps(res,indent=2))
print(len(cases),sum(c[3]=='ok' for c in cases),res['scores'])
