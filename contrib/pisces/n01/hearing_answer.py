"""Receive one anonymous state and one set of question vectors. No other inputs."""
import base64
import hashlib
import json
from pathlib import Path
import socket
import sys

import numpy as np

from chapter_answer import compare
from chapter_memory import BYTES, WIDTH, unpack


def choose(state,questions):
    history = unpack(state)
    records = []
    if not 1<=len(questions)<=24:
        raise ValueError("one query set")
    for order,wire in questions:
        if type(order) is not bool or not isinstance(wire,str) or len(wire)>10000:
            raise ValueError("query format")
        x = np.frombuffer(base64.b64decode(wire,validate=True),dtype="<f4")
        x = x.reshape(3 if order else 4,WIDTH)
        if not np.isfinite(x).all() or (np.linalg.norm(x,axis=-1)>1.001).any():
            raise ValueError("bad feature")
        topic = x[0]
        options = x[1:]
        prior = 0 if order else int((options@topic).argmax())
        records.append(dict(question_only=prior,result=compare(history,topic,options,order)))
    return records


def main():
    scope = [name for _,name in socket.if_nameindex()]
    denied = ["/workspace","/static","/speech","/semantic","/audio","/answers",
              "/questions","/transcript","/worker/chapter_listener.py","/worker/n01/hearing_worker.py"]
    if scope!=["lo"] or any(Path(p).exists() for p in denied):
        raise ValueError("query isolation failed")
    request = json.load(sys.stdin)
    if set(request)!={"memory","queries"}:
        raise ValueError("unexpected examiner information")
    state = base64.b64decode(request["memory"],validate=True)
    if len(state)!=BYTES:
        raise ValueError("wrong budget")
    result = choose(state,request["queries"])
    print(json.dumps(dict(scope=scope,bytes=len(state),state=hashlib.sha256(state).hexdigest(),
                          choices=result),allow_nan=False))
