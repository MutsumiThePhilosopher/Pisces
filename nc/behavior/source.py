from importlib import metadata
import ast,doctest,hashlib,time,resource,re,json
from collections import Counter
def sha(x):return hashlib.sha256(x).hexdigest()
def groups(name):
    d=metadata.distribution(name)
    files={}
    for f in d.files:
        if f.name.lower().startswith('license') and 'dist-info/' in str(f):
            files[str(f)]=sha(f.locate().read_bytes())
    assert files
    result=[]
    bad=0
    for f in sorted(d.files,key=str):
        if f.suffix!='.py' or f.parts[0]!=name or f.name.startswith('test') or set(f.parts)&{'tests','testing','parsing','crypto','benchmarks','_vendor','vendor','codegen','f2py','distutils','utilities'}:continue
        b=f.locate().read_bytes();files[str(f)]=sha(b)
        for n in ast.walk(ast.parse(b)):
            if not isinstance(n,ast.FunctionDef):continue
            doc=ast.get_docstring(n) or ''
            if '>>>' not in doc:continue
            try:examples=doctest.DocTestParser().get_examples(doc)
            except ValueError:
                bad+=1;continue
            cases=[]
            for e in examples:
                if not e.want.strip() or e.exc_msg or e.options.get(doctest.SKIP):continue
                if not re.search(r'\b'+re.escape(n.name)+r'\s*\(',e.source):continue
                cases.append((e.source.strip(),e.want.strip()))
            if cases:result.append((str(f),n,cases))
    return result,dict(files=files,version=d.version,malformed=bad)
if __name__=='__main__':
    for name in ['sympy','numpy']:
        r,m=groups(name)
        print(name,m['version'],m['malformed'],[k for k in m['files'] if 'LICENSE' in k])
        print(len(r),sum(len(t) for _,_,t in r),Counter(min(5,len(t)) for _,_,t in r))
    print(time.process_time(),resource.getrusage(0).ru_maxrss)
