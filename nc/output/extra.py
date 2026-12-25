from inventory import *
import json,re
from pathlib import Path
d=metadata.distribution('torch')
assert d.version=='2.9.1+cpu'
lic=next(f for f in d.files if 'dist-info' in str(f) and f.name=='LICENSE')
print(lic.locate().read_text()[:240])
files={str(lic):sha(lic.locate().read_bytes())}
old={tuple(sorted(r[0])) for r in json.load(open('sources.json'))['rows']}
rows={}
for f in sorted(d.files,key=str):
    if len(f.parts)!=2 or f.parts[0]!='torch' or f.suffix!='.py':continue
    b=f.locate().read_bytes()
    files[str(f)]=sha(b)
    for node in ast.walk(ast.parse(b)):
        if not isinstance(node,ast.Constant) or not isinstance(node.value,str) or '>>>' not in node.value:continue
        for k,s in enumerate(node.value.splitlines()):
            if not s.strip().startswith('>>>'):continue
            try:a=ast.parse(s.strip()[3:].strip())
            except SyntaxError:continue
            for n in ast.walk(a):
                if not isinstance(n,ast.Call) or not n.args or not isinstance(n.func,ast.Attribute) or n.func.attr not in ['tensor','Tensor'] or not isinstance(n.func.value,ast.Name) or n.func.value.id!='torch':continue
                v=n.args[0]
                if not isinstance(v,(ast.List,ast.Tuple)) or not 2<=len(v.elts)<=16:continue
                try:x=tuple(ast.literal_eval(v))
                except (ValueError,TypeError):continue
                if not all(type(i)==int and abs(i)<=9 for i in x) or tuple(sorted(x)) in old:continue
                rows.setdefault(x,[]).append([str(f),node.lineno,k])
print(len(rows),len({tuple(sorted(x)) for x in rows}))
Path('extra.json').write_text(json.dumps(dict(files=files,rows=list(rows.items()))))
print(time.process_time(),resource.getrusage(0).ru_maxrss)
