"""Recovered synthetic-only one-writer journal demo. No provider, real data or daemon."""
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import argparse,json,os,tempfile
from collections import Counter
from ..care_cp0.contracts import Observation
from ..care_c021.contracts import Episode
from ..care_c021.utility import Feedback
from .contracts import ConcernEvent,Opportunity
from .intervention import ActionEvent,Fixture,_journal_state
from .longitudinal import _world,_revoke,_auth,_add
from .longitudinal_v2 import _proposal
from .pilot_continuity import Admission,admit,execute_selected
from .concerns import reduce,select_concerns
from .inquiry import consume_synthetic_answer

LIMIT=16*1024*1024
KINDS={'header','grant','allow','revoke','observation','episode','feedback','concern','admission','action','effect','message','tick'}
def enc(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()

class Journal:
    def __init__(self,path,create=False):
        self.path=Path(path);self.rows=[];self.last='0'*64;self.size=0;self.fd=None
        flags=os.O_CLOEXEC|os.O_NOFOLLOW
        if create:
            self.fd=os.open(self.path,flags|os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
            self.add('header','synthetic',{'schema':1,'synthetic':True})
        else:
            fd=os.open(self.path,flags|os.O_RDONLY|os.O_NONBLOCK)
            try:
                import stat
                if not stat.S_ISREG(os.fstat(fd).st_mode):raise ValueError('not regular file')
                with os.fdopen(fd,'rb',closefd=False) as f: raw=f.read(LIMIT+1)
            finally: os.close(fd)
            if len(raw)>LIMIT or not raw.endswith(b'\n'):raise ValueError('invalid size/truncated journal')
            for line in raw.splitlines():
                r=json.loads(line);digest=r.pop('digest');self.validate(r)
                if digest!=sha256(enc(r)).hexdigest():raise ValueError('journal digest mismatch')
                self.rows.append(r);self.last=digest
            if not self.rows or self.rows[0]['data']!={'schema':1,'synthetic':True} or self.rows[0]['kind']!='header':raise ValueError('not a synthetic journal')
            self.size=len(raw)
    def validate(self,r):
        if set(r)!={'seq','prev','kind','scope','data'} or r['seq']!=len(self.rows) or r['prev']!=self.last or r['kind'] not in KINDS or not isinstance(r['scope'],str) or not isinstance(r['data'],dict) or (r['kind']=='header')!= (not self.rows) or len(self.rows)>=20000:raise ValueError('invalid journal frame')
    def add(self,kind,scope,data):
        if self.fd is None:raise ValueError('read-only replay')
        r=dict(seq=len(self.rows),prev=self.last,kind=kind,scope=scope,data=data);self.validate(r)
        d=sha256(enc(r)).hexdigest();out=enc(dict(r,digest=d))+b'\n'
        if self.size+len(out)>LIMIT:raise ValueError('journal capacity')
        n=os.write(self.fd,out)
        if n!=len(out):raise OSError('partial journal write')
        os.fsync(self.fd);self.rows.append(r);self.last=d;self.size+=len(out)
    def close(self):
        if self.fd is not None:os.close(self.fd);self.fd=None

class Backed(list):
    def __init__(self,j,kind,scope,values=()):super().__init__(values);self.j=j;self.kind=kind;self.scope=scope
    def append(self,x):self.j.add(self.kind,self.scope,asdict(x));super().append(x)

class LoggedFixture(Fixture):
    @classmethod
    def wrap(cls,fixture,j):
        obj=cls.__new__(cls);obj.__dict__.update(fixture.__dict__)
        obj.effects=Backed(j,'effect',obj.scope,fixture.effects);obj.messages=Backed(j,'message',obj.scope,fixture.messages)
        return obj

def decode(kind,d):
    d=dict(d)
    if kind=='observation':return Observation(**d)
    if kind=='episode':d['facts']=tuple(map(tuple,d['facts']));return Episode(**d)
    if kind=='feedback':d['context']=tuple(map(tuple,d['context']));return Feedback(**d)
    if kind=='action':d['refs']=tuple(d['refs']);return ActionEvent(**d)
    if kind in ('concern','admission'):
        if d.get('opportunity') is not None:
            o=d['opportunity'];d['opportunity']=Opportunity(**dict(o,refs=tuple(o['refs'])))
        if kind=='admission':d['world_refs']=tuple(d['world_refs']);return Admission(**d)
        return ConcernEvent(**d)
    raise ValueError('unknown typed event')

def summarize(j):
    summary={}
    for scope in sorted({r['scope'] for r in j.rows if r['kind']=='grant'}):
        rows=[r for r in j.rows if r['scope']==scope];actions=[decode('action',r['data']) for r in rows if r['kind']=='action'];_journal_state(actions)
        accepted={a.action_id for a in actions if a.kind=='accepted'};terminal={a.action_id for a in actions if a.kind in ('succeeded','failed','declined','unknown')}
        summary[scope]={'actions':dict(Counter(a.kind for a in actions)),'effects':sum(r['kind']=='effect' for r in rows),'messages':sum(r['kind']=='message' for r in rows),'unresolved':sorted(accepted-terminal),'revoked':any(r['kind']=='revoke' for r in rows)}
    return {'synthetic':True,'journal_records':len(j.rows),'digest':j.last,'scopes':summary}

def rebuild(j,lanes):
    admissions={s:[] for s in lanes}
    for s,l in lanes.items():
        rows=[r for r in j.rows if r['scope']==s];l.allowed=set();l.active=False
        for r in rows:
            k,d=r['kind'],r['data']
            if k=='grant':l.active=True
            elif k=='revoke':l.active=False;l.allowed.discard(d['ref'])
            elif k=='allow':l.allowed.add(d['ref'])
        def read(k):return [decode(k,r['data']) for r in rows if r['kind']==k]
        l.prior=tuple(read('episode'));l.feedback=Backed(j,'feedback',s,read('feedback'));l.events=Backed(j,'observation',s,read('observation'));l.concern_events=Backed(j,'concern',s,read('concern'));l.action_events=Backed(j,'action',s,read('action'));admissions[s]=Backed(j,'admission',s,read('admission'))
    return admissions

def demo(path, *, journal_factory=Journal, restart_writer=None):
    """Shared synthetic loop; default legacy behavior remains unchanged."""
    j=journal_factory(path,create=True)
    try:
        lanes,_,schedule,fixtures,idle,blockers,restarts=_world(7201)
        selected={'answered_help','refusal','revoked','direct_help'}
        lanes={s:l for s,l in lanes.items() if l.scenario in selected}
        for s,l in lanes.items():
            for k,items in [('episode',l.prior),('feedback',l.feedback)]:
                for e in items:j.add(k,s,asdict(e));j.add('allow',s,{'ref':e.ref})
        admissions=rebuild(j,lanes)
        for now in sorted(set(schedule)|idle|restarts):
            for s,event,observations in schedule.get(now,()):
                if s not in lanes:continue
                l=lanes[s]
                if event=='revoke':
                    j.add('revoke',s,{'ref':s+'-goal'});_revoke(l,now,observations)
                    for e in observations:j.add('allow',s,{'ref':e.ref})
                else:
                    if event=='arrival':j.add('grant',s,{'goal':l.goal,'operations':sorted(l.operations)});l.active=True
                    for e in observations:_add(l,e);j.add('allow',s,{'ref':e.ref})
            if now in restarts:
                if restart_writer is None:
                    restored=Journal(path);assert restored.last==j.last
                else:
                    j=restart_writer(j,path)
                admissions=rebuild(j,lanes)
            proposals={};cards=[];refs=set()
            for s,l in lanes.items():
                if not l.active:continue
                op,offers,_,_,worldrefs=_proposal(l,now)
                d=admit(op,offers,worldrefs,l.concern_events,l.action_events,admissions[s],_auth(l),now=now)
                if d.admission is not None:
                    proposals[s]=(d,op);cards.extend(c for c in reduce(l.concern_events,s,now,l.allowed) if c.id==op.id);refs.update(l.allowed)
            if now in blockers:j.add('tick','synthetic',{'at':now,'selected':'other'});continue
            board=select_concerns(cards,allowed_refs=refs,slots=1,bytes_budget=4096)
            s=next((s for s,(_,o) in proposals.items() if board['decisions'].get('care:'+o.id)=='selected'),None)
            j.add('tick','synthetic',{'at':now,'selected':s,'restart':now in restarts})
            if s is None:continue
            l=lanes[s];d,_=proposals[s]
            op,offers,q,_,worldrefs=_proposal(l,now)
            f=LoggedFixture.wrap(fixtures[s][0 if d.offer.operation=="ask_user" else 1],j)
            result,_=execute_selected(d.admission,d.offer,op,worldrefs,l.concern_events,l.action_events,
                                      admissions[s],_auth(l),f,now=now,current_offers=offers)
            if result is not None and q is not None and result.verified:
                answer=consume_synthetic_answer(q,result,f,subject=l.subject,scope=s,at=now,allowed_action_ids={result.action_id})
                if answer is not None:_add(l,answer);j.add('allow',s,{'ref':answer.ref})
        report=summarize(j)
    finally:j.close()
    return report

def main():
    p=argparse.ArgumentParser();p.add_argument('--synthetic',action='store_true',required=True);p.add_argument('operation',choices=['demo','replay']);p.add_argument('--journal');a=p.parse_args()
    if a.operation=='demo':
        path=a.journal or str(Path(tempfile.mkdtemp(prefix='care-synthetic-'))/'journal.jsonl');r=demo(path)
    else:
        if not a.journal:p.error('replay requires journal')
        path=a.journal;r=summarize(Journal(path))
    print(json.dumps(dict(path=path,**r),sort_keys=True,indent=2))
if __name__=='__main__':main()
