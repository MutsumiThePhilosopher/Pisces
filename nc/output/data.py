from inventory import *
import numpy as np,statistics,inspect,sys,json
from pathlib import Path
sys.path.insert(0,'../next')
from sources import tokens,feature
banks={'base':'sum min max ptp argmin argmax count_nonzero','equiv':'nansum nanmin nanmax nanargmin nanargmax','novel':'median_low median_high mode'}
def program(group,name):
    return getattr(statistics if group=='novel' else np,name)
def execute(group,inputs):
    def run(name,v):
        fn=program(group,name)
        z=fn(list(v))
        assert isinstance(z,(np.integer,int)) and -144<=z<=144
        return int(z)
    return np.array([[run(n,row) for row in inputs] for n in banks[group].split()])
def main():
    files,rows=inventory()
    ids=sorted({tuple(sorted(x)) for x in rows})
    assert len(ids)==179
    groups=np.array([ids.index(tuple(sorted(x))) for x in rows])
    dev=np.isin(groups,np.random.default_rng(48300000).permutation(179)[:60])
    assert not set(groups[dev])&set(groups[~dev])
    codes={};meta=dict(files=files,rows=list(rows.items()),funcs={},versions=[np.__version__,sys.version])
    for g,names in banks.items():
        full=[];clean=[]
        for name in names.split():
            fn=inspect.unwrap(program(g,name))
            src=inspect.getsource(fn)
            node=ast.parse(src).body[0]
            body=ast.Module(body=node.body[1:] if ast.get_docstring(node) else node.body,type_ignores=[])
            ts=tokens(ast.unparse(body))[:256]
            own=set(tokens(name))
            full.append(feature(ts));clean.append(feature([t for t in ts if t not in own]))
            meta['funcs'][name]=[sha(src.encode()),sha(Path(inspect.getsourcefile(fn)).read_bytes()),len(ts)]
        codes[g]=np.stack(full);codes[g+'_clean']=np.stack(clean)
    q=np.full((len(rows),16),19,int)
    for i,v in enumerate(rows):q[i,:len(v)]=np.array(v)+9
    inputs=[v for v,d in zip(rows,dev) if not d]
    y=execute('base',inputs)
    np.savez_compressed('inputs.npz',q=np.eye(20,dtype='f')[q].reshape(len(q),320),dev=dev,groups=groups,y=y,**codes)
    Path('sources.json').write_text(json.dumps(meta,sort_keys=True))
    print(len(inputs),dev.sum(),[len(np.unique(codes[g],axis=0)) for g in banks])
    print(time.process_time(),resource.getrusage(0).ru_maxrss)
if __name__=='__main__':main()
