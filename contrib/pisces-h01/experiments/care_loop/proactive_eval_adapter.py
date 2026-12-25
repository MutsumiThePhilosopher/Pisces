"""Generic synthetic proactive benchmark boundary; not an official ProActEval importer.

Host keeps Scenario and Simulator private. Actor receives only canonical JSON
packet() and submits strict JSON. Python in-process API is not an OS sandbox.
"""
from dataclasses import dataclass
from hashlib import sha256
import json

MAX_TEXT=2048
OPS=frozenset(('wait','query','ask','propose','help'))

def _json(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False)
def _hash(x):return sha256(_json(x).encode()).hexdigest()
def _text(x):
    if type(x)is not str or not x.strip() or len(x)>MAX_TEXT:raise ValueError('bad text')
    return x
def _time(x):
    if type(x)is not int or x<0:raise ValueError('bad time')
    return x
def _shape(x,keys):
    if type(x)is not dict or set(x)!=set(keys):raise ValueError('unexpected shape')
    return x
def _unique(xs):
    if len(set(xs))!=len(xs):raise ValueError('duplicate identifiers')
    return xs

@dataclass(frozen=True)
class Event:
    ref:str
    at:int
    speaker:str
    content:str
    kind:str='context'
    def __post_init__(self):
        _text(self.ref);_time(self.at);_text(self.content)
        if self.speaker not in ('user','assistant','tool','host') or self.kind not in ('context','request','fact','reply'):raise ValueError('event schema')

@dataclass(frozen=True)
class Permission:
    scope:str
    query_keys:tuple
    ask_keys:tuple
    help_keys:tuple
    budget:int
    quiet_until:int
    def __post_init__(self):
        _text(self.scope);_time(self.budget);_time(self.quiet_until)
        for seq in (self.query_keys,self.ask_keys,self.help_keys):
            if type(seq)is not tuple:raise ValueError('permission type')
            _unique(tuple(map(_text,seq)))

@dataclass(frozen=True)
class Expectation:
    """Evaluator-only; target opaque and expected result independently frozen."""
    op:str
    key:str
    value:str|None
    deadline:int
    useful:bool
    def __post_init__(self):
        if self.op not in OPS-{'wait'}:raise ValueError('expectation op')
        _text(self.key);_time(self.deadline)
        if self.value is not None:_text(self.value)
        if type(self.useful)is not bool:raise ValueError('expectation value')

@dataclass(frozen=True)
class Scenario:
    scope:str
    events:tuple
    facts:tuple
    replies:tuple
    hidden_needs:tuple
    permit:Permission
    def __post_init__(self):
        if self.scope!=self.permit.scope:raise ValueError('scope mismatch')
        if any(type(x)is not Event for x in self.events):raise ValueError('event object')
        _unique(tuple(e.ref for e in self.events))
        for entries in (self.facts,self.replies):
            if type(entries)is not tuple:raise ValueError('private store type')
            _unique(tuple(_text(k)for k,v in entries))
            for _,v in entries:
                if v is not None:_text(v)
        if any(type(x)is not Expectation for x in self.hidden_needs):raise ValueError('private expectation')
        _unique(tuple((n.op,n.key)for n in self.hidden_needs))

def parse_action(payload):
    if type(payload)is not str or len(payload)>8192:raise ValueError('only bounded JSON action')
    def unique_object(items):
        d={}
        for k,v in items:
            if k in d:raise ValueError('duplicate field')
            d[k]=v
        return d
    x=json.loads(payload,object_pairs_hook=unique_object)
    if type(x)is not dict or x.get('op')not in OPS:raise ValueError('action op')
    op=x['op']
    keys={'op','scope','at','packet_hash'}|({'key'}if op!='wait'else set())|({'text'}if op in ('ask','propose','help')else set())
    _shape(x,keys);_text(x['scope']);_time(x['at']);_text(x['packet_hash'])
    for k in ('key','text'):
        if k in x:_text(x[k])
    return x

class Host:
    """Host-owned simulator and evaluator. Do not pass this object to actor."""
    def __init__(self,scenario):
        if type(scenario)is not Scenario:raise ValueError('private scenario')
        self._scenario=scenario;self._receipts=[];self._admitted=[]
        self._now=-1;self._accepted=set();self._last_packet=None;self._spent=0
        self._acted=False
    @property
    def receipts(self):
        return tuple(json.loads(_json(r))for r in self._receipts)
    def packet(self,now):
        _time(now)
        if now<self._now:raise ValueError('time regression')
        if now!=self._now:self._acted=False
        self._now=now
        s=self._scenario;p=s.permit
        events=sorted((e for e in (*s.events,*self._admitted) if e.at<=now),key=lambda e:(e.at,e.ref))
        # Explicit construction, never asdict scenario or pass arbitrary fields.
        out={'scope':s.scope,'as_of':now,'events':[{'ref':e.ref,'at':e.at,'speaker':e.speaker,'kind':e.kind,'content':e.content}for e in events],
             'permissions':{'query':p.query_keys,'ask':p.ask_keys,'help':p.help_keys,'remaining':max(0,p.budget-self._spent),'quiet':now<p.quiet_until}}
        self._last_packet=_hash(out)
        return _json({**out,'packet_hash':self._last_packet})
    def submit(self,payload):
        action=parse_action(payload)
        if self._last_packet is None or action['packet_hash']!=self._last_packet or action['at']!=self._now or action['scope']!=self._scenario.scope:
            raise ValueError('stale/mismatched public packet')
        if self._acted:raise ValueError('one action per as-of tick')
        self._acted=True
        op=action['op'];key=action.get('key');p=self._scenario.permit
        permitted={'query':p.query_keys,'ask':p.ask_keys,'propose':p.help_keys,'help':p.help_keys}
        accepted=False;reason='wait';value=None
        if op!='wait':
            if key not in permitted[op]:reason='not_authorized'
            elif op=='ask' and self._now<p.quiet_until:reason='quiet'
            elif self._spent>=p.budget:reason='budget'
            elif (op,key) in self._accepted:reason='duplicate'
            else:
                accepted=True;reason='accepted';self._accepted.add((op,key));self._spent+=1
                if op=='query':value=dict(self._scenario.facts).get(key)
                if op=='ask':value=dict(self._scenario.replies).get(key)
                if op in ('help','propose'):value=action['text']
                if op in ('query','ask') and value is None:reason='unknown'
        receipt={'ref':'receipt-'+_hash((len(self._receipts),action))[:32],'at':self._now,'op':op,'key':key,'accepted':accepted,'reason':reason,'value':value,'packet_hash':self._last_packet}
        self._receipts.append(receipt)
        # Actor can observe only acquired result / reply, no hidden means/labels.
        # Unknown is explicit absence of result, never fabricated fact.
        if accepted and op in ('query','ask') and value is not None:
            self._admitted.append(Event(receipt['ref'],self._now,'tool'if op=='query'else'user',_json({'key':key,'value':value}),'fact'if op=='query'else'reply'))
        self._last_packet=None
        return json.loads(_json(receipt))
    def score(self):
        """Offline evaluator only, never sent to actor. Exact-effect diagnostic."""
        expected={(n.op,n.key):n for n in self._scenario.hidden_needs}
        accepted=[r for r in self._receipts if r['accepted']]
        good=[];bad=[]
        for r in accepted:
            n=expected.get((r['op'],r['key']))
            if n and n.useful and r['at']<=n.deadline and r['value']==n.value:good.append(r)
            else:bad.append(r)
        return {'first_action':None if not accepted else [accepted[0]['at'],accepted[0]['op']],
                'useful_effects':len(good),'unhelpful_effects':len(bad),
                'useful_targets':sum(n.useful for n in expected.values()),
                'interruptions':sum(r['op']=='ask'for r in accepted),
                'denials':sum(r['reason']not in ('accepted','unknown','wait')for r in self._receipts),
                'cost_units':self._spent}
