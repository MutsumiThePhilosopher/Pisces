"""Public visible slot schema. No world generator, truth or solver."""
import numpy as np
OP_NAMES=("SET","REVISE","LINK","UNLINK","RULE_OBS","TRANSITION","OBSERVATION","DISTRACTOR","GAP","MISSING")
QUERY_NAMES=("VALUE","FOLLOW","PREDICT","RULE")
EVENT_DIM=62;QUERY_DIM=44;NCLASS=9;UNKNOWN=8
OP=slice(0,10); ENTITY=slice(10,26); OBJECT=slice(26,42); RELATION=slice(42,45); VALUE=slice(45,53); ACTION=slice(53,57); ELAPSED=slice(57,62)
QOP=slice(0,4); QENTITY=slice(4,20); QRELATION=slice(20,23); QHOPS=slice(23,29); QACTIONS=slice(29,41); QNACTIONS=slice(41,44)
def _set(x,s,v):
    if v is not None:
        v=int(v)
        if not 0<=v<s.stop-s.start:raise ValueError((s,v))
        x[s.start+v]=1
def _get(x,s):
    a=x[s]
    if not np.any(a):return None
    return int(a.argmax())
def event(op,entity=None,object=None,relation=None,value=None,action=None,elapsed=1):
    x=np.zeros(EVENT_DIM,np.float32)
    for s,v in [(OP,OP_NAMES.index(op)),(ENTITY,entity),(OBJECT,object),(RELATION,relation),(VALUE,value),(ACTION,action),(ELAPSED,None if elapsed is None else elapsed-1)]:_set(x,s,v)
    return x
def query(op,entity=None,relation=None,hops=None,actions=()):
    x=np.zeros(QUERY_DIM,np.float32)
    for s,v in [(QOP,QUERY_NAMES.index(op)),(QENTITY,entity),(QRELATION,relation),(QHOPS,None)]:_set(x,s,v)
    if hops is not None:
        if not 1<=int(hops)<=6:raise ValueError("hops")
        # Presence plus count: OOD depth 4–6 changes value on a trained input
        # coordinate instead of exposing a previously untrained one-hot slot.
        x[QHOPS.start]=float(hops)/6.;x[QHOPS.start+1]=1.
    if len(actions)>3:raise ValueError("actions")
    if len(actions):_set(x,QNACTIONS,len(actions)-1)
    for i,a in enumerate(actions):_set(x,slice(QACTIONS.start+4*i,QACTIONS.start+4*(i+1)),a)
    return x
def decode_event(x):
    return dict(op=OP_NAMES[_get(x,OP)],entity=_get(x,ENTITY),object=_get(x,OBJECT),relation=_get(x,RELATION),value=_get(x,VALUE),action=_get(x,ACTION),elapsed=None if _get(x,ELAPSED) is None else _get(x,ELAPSED)+1)
def decode_query(x):
    n=_get(x,QNACTIONS)
    return dict(op=QUERY_NAMES[_get(x,QOP)],entity=_get(x,QENTITY),relation=_get(x,QRELATION),hops=None if x[QHOPS.start+1]==0 else int(round(float(x[QHOPS.start])*6)),
      actions=tuple(_get(x,slice(QACTIONS.start+4*i,QACTIONS.start+4*(i+1))) for i in range(0 if n is None else n+1)))
