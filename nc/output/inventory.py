import ast,hashlib,time,resource
from importlib import metadata
from collections import Counter
def sha(b):return hashlib.sha256(b).hexdigest()
def inventory():
    dist=metadata.distribution('numpy')
    assert dist.version=='2.3.5'
    files={};seen={}
    for f in sorted(dist.files,key=str):
        if 'tests' not in f.parts or f.parts[0]!='numpy' or not f.name.startswith('test_') or f.suffix!='.py':continue
        if set(f.parts)&{'f2py','distutils','testing','random'}:continue
        b=f.locate().read_bytes();files[str(f)]=sha(b)
        for node in ast.walk(ast.parse(b)):
            if not isinstance(node,ast.Call) or not isinstance(node.func,ast.Attribute) or not node.args:continue
            if node.func.attr not in ('array','asarray') or not isinstance(node.func.value,ast.Name) or node.func.value.id!='np':continue
            v=node.args[0]
            if not isinstance(v,(ast.Tuple,ast.List)) or not 2<=len(v.elts)<=16:continue
            try:x=tuple(ast.literal_eval(v))
            except (ValueError,TypeError):continue
            if all(type(i)==int and -9<=i<=9 for i in x):seen.setdefault(x,[]).append((str(f),node.lineno))
    return files,seen
if __name__=='__main__':
    files,rows=inventory()
    print(len(files),len(rows),Counter(map(len,rows)),len({tuple(sorted(t)) for t in rows}))
    print(time.process_time(),resource.getrusage(0).ru_maxrss)
