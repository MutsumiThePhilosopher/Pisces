import sys,sysconfig
sys.path.insert(0,'../next')
from fit import Local,project,cost
from sources import *
import torch,csv
from collections import defaultdict
modules='_pydecimal _pydatetime calendar statistics fractions dataclasses enum functools textwrap difflib heapq collections/__init__ numbers pprint random string inspect copy typing doctest unittest/case unittest/mock argparse contextlib csv uuid pathlib pathlib/_local ast pickle weakref warnings types graphlib decimal'.split()
prior=Path('../next')
def extract():
    root=Path(sysconfig.get_path('stdlib'))
    used={h for p in json.loads((prior/'sources.json').read_text()).values() for row in p['rows'] for h in row[2:]}
    manifest=dict(license=sha((root/'LICENSE.txt').read_bytes()),version=sys.version,files={},rows=[])
    items=defaultdict(list)
    xs=[];qs=[];overlap=[]
    for mod in modules:
        path=root/(mod+'.py')
        if not path.exists():manifest['files'][mod]=None;continue
        raw=path.read_bytes()
        manifest['files'][mod]=sha(raw)
        for node in ast.walk(ast.parse(raw)):
            if not isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)):continue
            doc=ast.get_docstring(node) or ''
            if not doc:continue
            names=[]
            for part in ast.walk(ast.Module(body=node.body[1:],type_ignores=[])):
                if isinstance(part,(ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)):break
                if isinstance(part,ast.Name):names.append(part.id)
                if isinstance(part,ast.Attribute):names.append(part.attr)
            else:
                own=set(tokens(node.name))
                p=[x for x in tokens(re.split(r'>>>|\.\. |:param|:class:|Examples|Parameters',doc)[0]) if x not in own][:96]
                a=[x for x in tokens(' '.join(names)) if x not in own][:256]
                if len(a)<8 or len(p)<5:continue
                ha,hp=[sha(' '.join(seq).encode()) for seq in (a,p)]
                if ha in used or hp in used:continue
                used.update([ha,hp])
                items[mod].append(len(xs))
                manifest['rows'].append([mod,node.lineno,ha,hp])
                xs.append(feature(a));qs.append(feature(p));overlap.append(len(set(a)&set(p)))
    rng=np.random.default_rng(35112026)
    queues={m:list(rng.permutation(ids)[:5*(len(ids)//5)].reshape(-1,5)) for m,ids in items.items()}
    blocks=[]
    while sum(bool(v) for v in queues.values())>=5:
        names=sorted(queues,key=lambda m:-len(queues[m]))[:5]
        blocks.append([queues[m].pop() for m in names])
    Path('oss_source.json').write_text(json.dumps(manifest))
    print('eligible, blocks, selected',len(xs),len(blocks),25*len(blocks),flush=True)
    assert len(blocks)>0
    return np.stack(xs),np.stack(qs),np.array(overlap),np.array(blocks)
def get(k,phase,seed):
    net=Local('delta' if k=='random' else k,phase)
    with np.load(prior/f'weights/{k}_{phase}_{seed}.npz') as a:
        net.load_state_dict({n:torch.tensor(a[n]) for n in net.state_dict()})
    with np.load(prior/f'weights/encoder{seed}.npz') as a:
        w=torch.tensor(a['random' if k=='random' else 'w'])
    return net.eval().requires_grad_(False),w
@torch.no_grad()
def trial(x,q,groups,k,ph,seed):
    net,w=get(k,ph,seed)
    ids=np.stack([np.roll(groups,-j,axis=1) for j in range(5)],1).reshape(-1,5)
    raw=torch.tensor(x[ids[:,:4]])
    hx=project(raw,w)
    m=net.encode(hx)
    donor=np.roll(np.arange(len(ids)).reshape(-1,5),-1,axis=1).flatten()
    steps=[0,1,4,8,16] if k=='rec' else [4] if k=='ff' else [0]
    memories={str(t):net.advance(m,t,t) for t in steps} if ph=='idle' else {}
    r=np.random.default_rng(17665)
    qi=np.take_along_axis(groups,r.random(groups.shape).argsort(1),1).repeat(5,0)
    rawq=torch.tensor(q[qi])
    z=project(rawq,w)
    scores={str(t):(net.read(net.combine(memories[str(t)],z)) if ph=='idle' else net(m,z,t)) for t in steps}
    if k=='rec':
        if ph=='idle':
            scores['swap']=net.read(net.combine(memories['4'][donor],z))
            scores['clear']=net.read(net.combine(torch.zeros_like(m),z))
        else:
            scores['swap']=net(m[donor],z,4)
            scores['clear']=net(torch.zeros_like(m),z,4)
    if k=='delta':
        scores['raw']=torch.cat([rawq@raw.transpose(1,2),torch.zeros(len(ids),5,1)],-1)
    y=(qi[:,:,None]==ids[:,None,:]).argmax(-1)
    return {tag:u.numpy() for tag,u in scores.items()},qi,y
def run():
    x,q,ov,blocks=extract()
    np.savez_compressed('oss_inputs.npz',x=x,q=q,overlap=ov,blocks=blocks)
    Path('oss').mkdir(exist_ok=True)
    for cond,b in [('within',blocks),('mixed',blocks.transpose(0,2,1))]:
        result={}
        for k in ('rec','ff','delta','random','none','pool','gru'):
            for ph in (['query','idle'] if k in ('rec','ff') else ['query']):
                for seed in (11,23,47):
                    vals,qi,y=trial(x,q,b.reshape(-1,5),k,ph,seed)
                    for tag,z in vals.items():result.setdefault(f'{k}_{ph}_{tag}',[]).append(z)
        np.savez_compressed(f'oss/{cond}.npz',qi=qi,y=y,**{k:np.stack(v) for k,v in result.items()})
        print(cond,cost())
if __name__=='__main__':run()
