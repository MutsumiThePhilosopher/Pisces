"""Numeric-only, streaming H05 worker using the frozen G35 syscall boundary."""
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))

from h05_open_learning_core import ACTIVE_CAP, EVENT_WIDTH, HIDDEN, SLOTS, STATE_BYTES, WIDTH, load_core
from codec import canonical, decode_arrays, digest, encode_arrays
from seal import boot_network_guard, denied_probes, seal

FRAME_LIMIT = 32768
MAX_SEQUENCE = 200000


def receive():
    raw = sys.stdin.buffer.readline(FRAME_LIMIT + 1)
    if not raw or len(raw) > FRAME_LIMIT or not raw.endswith(b"\n"):
        raise ValueError("missing or oversized numerical input")
    return json.loads(raw)


def send(message):
    sys.stdout.buffer.write(canonical(message)+b"\n")
    sys.stdout.buffer.flush()


def state_record(core,state):
    return encode_arrays(core.checkpoint(state),STATE_BYTES)


def main():
    guard = boot_network_guard()
    path = Path(sys.argv[1])
    if hashlib.sha256(path.read_bytes()).hexdigest() != sys.argv[2]:
        raise ValueError("frozen model bytes changed")
    core = load_core(path)
    state = core.initialize()
    core.feedback(state,np.zeros(EVENT_WIDTH,np.float32))
    core.readout(core.begin_query(state,np.zeros(WIDTH,np.float32)))
    violations = []
    def audit(event,args):
        if event == "open" or event.startswith("socket.") or event in ("os.listdir","os.scandir","subprocess.Popen","os.system"):
            violations.append(event)
            raise PermissionError("interface outside sealed numeric protocol")
    policy = seal()
    probes = denied_probes()
    sys.addaudithook(audit)
    reference = state_record(core,state)
    active_upper = 2*(2*STATE_BYTES + 2*WIDTH*4) + 3*SLOTS*HIDDEN*4 + SLOTS*4
    if active_upper > ACTIVE_CAP:
        raise ValueError("numerical work exceeds bound")
    send(dict(stage="sealed",policy=policy,bootstrap=guard,probes=probes,model_sha256=sys.argv[2],
              state_bytes=STATE_BYTES,query_bytes=WIDTH*4,output_bytes=SLOTS*4,
              conservative_numeric_bytes=active_upper))
    counts = dict(restore=0,read=0,feedback=0)
    costs = counts.copy()
    for sequence in range(MAX_SEQUENCE):
        request = receive()
        if not isinstance(request,dict) or type(request.get("seq")) is not int or request["seq"]!=sequence:
            raise ValueError("invalid operation sequence")
        op = request.get("op")
        if op == "close" and set(request)=={"seq","op"}:
            send(dict(stage="closed",counts=counts,compute_ns=costs,violations=violations,
                      peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
            return
        if op not in counts or set(request)!={"seq","op","numeric"}:
            raise ValueError("unsupported numerical operation")
        bound = {"restore":STATE_BYTES,"read":WIDTH*4,"feedback":EVENT_WIDTH*4}[op]
        packet = decode_arrays(request["numeric"],bound)
        start = time.process_time_ns()
        if op == "restore":
            state = core.restore(packet)
            reference = state_record(core,state)
            result = {"state_sha256":digest(reference)}
        else:
            key = "query" if op=="read" else "event"
            shape = WIDTH if op=="read" else EVENT_WIDTH
            if set(packet)!={key} or packet[key].dtype!=np.float32 or packet[key].shape!=(shape,):
                raise ValueError("wrong numerical packet schema")
            numeric = packet[key]
            if op=="read":
                values=core.readout(core.begin_query(state,numeric))
                if values.shape!=(SLOTS,) or not np.isfinite(values).all() or reference!=state_record(core,state):
                    raise ValueError("readout mutated state or returned invalid logits")
                result=dict(logits=values.tolist(),state_sha256=digest(reference),query_sha256=digest(request["numeric"]))
                del values
            else:
                state=core.feedback(state,numeric)
                reference=state_record(core,state)
                result=dict(state=reference,state_sha256=digest(reference),event_sha256=digest(request["numeric"]))
            del numeric
        costs[op] += time.process_time_ns()-start
        counts[op] += 1
        send(dict(seq=sequence,**result))
        del request,packet,result
    raise ValueError("sealed operation limit reached")


if __name__ == "__main__":
    main()
