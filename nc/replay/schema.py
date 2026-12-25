"""Public, deterministic codec only. Contains no history generator or evaluator."""
import hashlib
import numpy as np
D = 41
NCLASS = 4
NENTITY = 8
OPS = {"set":0, "link":1, "rule":2, "move":3, "state":4, "follow":5,
       "predict":6, "tick":7, "correct":8}
# [0:9] kind, [9:17] subject, [17:25] object, [25:29] value,
# [29:33] action, [33:36] hops(index 1..3), [36:41] elapsed 1..5.
SCHEMA = {"schema_version":1, "dtype":"float32", "shape":[D],
          "op": OPS, "slots":{"subject":[9,17],"object":[17,25],"value":[25,29],
                               "action":[29,33],"hops":[33,36],"elapsed":[36,41]}}

def bucket(name: str) -> int:
    return int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "big")%NENTITY

def encode(kind, subject=None, obj=None, value=None, action=None, hops=None, elapsed=None):
    x=np.zeros(D,dtype=np.float32)
    x[OPS[kind]]=1
    if subject is not None: x[9+bucket(subject)]=1
    if obj is not None: x[17+bucket(obj)]=1
    if value is not None: x[25+int(value)]=1
    if action is not None: x[29+int(action)]=1
    if hops is not None:
        if hops not in (1,2,3): raise ValueError("hop domain")
        x[32+int(hops)]=1
    if elapsed is not None:
        if elapsed not in (1,2,3,4,5): raise ValueError("elapsed domain")
        x[35+int(elapsed)]=1
    return x

def tick_features(dt=1):
    return encode("tick",elapsed=dt)

