"""Internal closed worker; only one numeric question may arrive after seal.
Starts via Python -I in an empty cwd; stdin is the only admitted data channel.
"""
from __future__ import annotations
import sys, os, json, hashlib, time

# Install audit before third-party/model imports, and never record file contents.
phase="bootstrap"
reads=[]
network=[]
project_allowed=None
project_root=None
runtime_roots=tuple(os.path.realpath(p) for p in sys.path if os.path.isabs(p))
harness_root=os.path.dirname(os.path.abspath(__file__))
def audit(event,args):
    if event in {"open","os.listdir","os.scandir","os.stat"}:
        if len(reads)<20000:
            arg=args[0] if args else None
            if isinstance(arg,(str,bytes,int)):
                name=os.fsdecode(arg) if not isinstance(arg,int) else f"fd:{arg}"
            else: name=f"<{type(arg).__name__}>"
            reads.append({"phase":phase,"event":event,"path":name,"mode":str(args[1]) if len(args)>1 else None})
            if phase=="load_core" and project_allowed is not None and isinstance(name,str):
                resolved=os.path.realpath(name) if not name.startswith("fd:") else name
                # Trust fixed source, model and named Python runtime dependencies, never arbitrary
                # host workspace or home. Stage contains no dataset/evaluator modules.
                runtime=any(resolved==p or resolved.startswith(p+os.sep) for p in runtime_roots)
                fixed=resolved in project_allowed
                fixed_cache=any(resolved.startswith(os.path.join(os.path.dirname(p),"__pycache__",os.path.basename(p)[:-3]+".")) and resolved.endswith(".pyc") for p in project_allowed if p.endswith(".py"))
                diagnostic=resolved in {"/proc/self/maps",os.path.realpath("/proc/self/maps"),os.path.abspath(__file__)}
                directory=event in {"os.listdir","os.scandir"} and resolved in {project_root,harness_root}
                if not (runtime or fixed or fixed_cache or diagnostic or directory):
                    raise PermissionError("unapproved bootstrap path: "+name)
                if event=="open" and len(args)>2 and isinstance(args[2],int) and args[2] & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND):
                    raise PermissionError("bootstrap write forbidden: "+name)
        else:raise RuntimeError("file audit event limit exceeded")
    if event.startswith("socket."):
        if len(network)>=1000: raise RuntimeError("network audit event limit exceeded")
        network.append({"phase":phase,"event":event})
sys.addaudithook(audit)

import importlib.util
import numpy as np
# -I removes script dir from sys.path. Insert only trusted harness path.
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from codec import unpack, decode_arrays, encode_arrays, digest
from seal import seal, denied_probes, boot_network_guard

def receive(limit):
    raw=sys.stdin.buffer.readline(limit+1)
    if not raw or len(raw)>limit or not raw.endswith(b"\n"):
        raise ValueError("missing, invalid or oversized input frame")
    return json.loads(raw)

def send(obj):
    sys.stdout.write(json.dumps(obj,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n")
    sys.stdout.flush()

def impl():
    global phase,project_allowed,project_root
    boot_guard=boot_network_guard()
    boot=receive(9*1024*1024)
    if set(boot)!={"core_path","core_sha256","model_path","model_sha256","profile_sha256","scope","max_state_bytes","dependencies","query_width","classes","ticks","elapsed"}:
        raise ValueError("invalid bootstrap envelope")
    max_bytes=boot["max_state_bytes"]
    if type(max_bytes) is not int or not 1<=max_bytes<=4*1024*1024:
        raise ValueError("invalid state budget")
    if not 1<=boot["query_width"]<=65536 or not 2<=boot["classes"]<=65536 or not 0<=boot["ticks"]<=64:
        raise ValueError("invalid experiment configuration")
    if not 0<=boot["elapsed"]<=64:
        raise ValueError("invalid elapsed time")
    def checked_file(key):
        path=boot[key+"_path"]
        if not isinstance(path,str) or not os.path.isabs(path):
            raise ValueError("trusted module/model path must be absolute")
        with open(path,"rb") as fd:
            sha=hashlib.file_digest(fd,"sha256").hexdigest()
        if sha!=boot[key+"_sha256"]:
            raise ValueError(key+" hash mismatch")
        return path
    core_path=checked_file("core")
    model_path=checked_file("model")
    dependencies=boot["dependencies"]
    if not isinstance(dependencies,dict) or len(dependencies)>32:
        raise ValueError("invalid dependency manifest")
    for path,expected in dependencies.items():
        if not os.path.isabs(path) or not path.endswith(".py"):
            raise ValueError("invalid core dependency path")
        with open(path,"rb") as fd:
            if hashlib.file_digest(fd,"sha256").hexdigest()!=expected:
                raise ValueError("core dependency hash mismatch")
    locked_profile=digest({"core":boot["core_sha256"],"dependencies":{os.path.basename(p):sha for p,sha in dependencies.items()}})
    if locked_profile!=boot["profile_sha256"]:raise ValueError("fixed implementation profile mismatch")
    project_root=os.path.dirname(core_path)
    project_allowed={core_path,model_path,*dependencies}
    phase="load_core"
    # Sibling helpers permitted if needed. Core must not import dataset/evaluator.
    sys.path.insert(0,os.path.dirname(core_path))
    module_spec=importlib.util.spec_from_file_location("h05_fixed_core",core_path)
    module=importlib.util.module_from_spec(module_spec)
    sys.modules[module_spec.name]=module
    module_spec.loader.exec_module(module)
    core=module.load_core(model_path)
    if any(name in sys.modules for name in ("data","dataset","train","evaluator","baseline_data")):
        raise RuntimeError("data generator/trainer imported into closed worker")
    # Warm only public zero input before sealing; actual history/state and query are absent.
    import contextlib
    torch=sys.modules.get("torch")
    if torch is not None: torch.set_num_threads(1)
    with torch.no_grad() if torch is not None else contextlib.nullcontext():
        dummy=core.initialize(seed=0)
        _=core.readout(dummy,np.zeros(boot["query_width"],dtype=np.float32))
        _=core.advance(dummy,1,1)
    del dummy, _
    phase="sealing"
    policy=seal()
    phase="sealed_probe"
    probes=denied_probes()
    sealed_wall=time.time_ns()
    send({"stage":"sealed","policy":policy,"bootstrap_network_guard":boot_guard,"probes":probes,"sealed_wall_ns":sealed_wall})
    # Snapshot arrives only AFTER filesystem/network closure. The model never receives
    # the original event stream, evaluator, world identifier or future label.
    phase="sealed_restore"
    sf=receive(9*1024*1024)
    if set(sf)!={"snapshot"}: raise ValueError("expected snapshot only")
    snapshot=sf["snapshot"]
    arrays,watermark,tick=unpack(snapshot,model_sha256=boot["model_sha256"],profile_sha256=boot["profile_sha256"],scope=boot["scope"],max_bytes=max_bytes)
    state=core.restore(arrays)
    exported=encode_arrays(core.checkpoint(state),max_bytes=max_bytes)
    if exported!=snapshot["payload"]["numeric"]: raise RuntimeError("restore did not faithfully roundtrip numeric checkpoint")
    send({"stage":"state_ready","checkpoint_sha256":snapshot["sha256"],"state_bytes":exported["state_bytes"],"watermark":watermark,"tick":tick,"restored_wall_ns":time.time_ns()})
    phase="sealed_query"
    frame=receive(1024*1024)
    if set(frame)!={"numeric"}:
        raise ValueError("query frame may only carry numeric current question")
    q=decode_arrays(frame["numeric"],max_bytes=min(boot["query_width"]*8,4*65536))
    if set(q)!={"query"} or q["query"].shape!=(boot["query_width"],) or q["query"].dtype!=np.dtype("float32"):
        raise ValueError("query schema mismatch")
    t0=time.perf_counter_ns();
    with torch.no_grad() if torch is not None else contextlib.nullcontext():
        if boot["ticks"]:
            state=core.advance(state,boot["elapsed"],boot["ticks"])
        logits=np.asarray(core.readout(state,q["query"]),dtype=np.float32).reshape(-1)
    took_ns=time.perf_counter_ns()-t0
    if logits.shape!=(boot["classes"],) or not np.all(np.isfinite(logits)):
        raise ValueError("invalid model readout")
    end=encode_arrays(core.checkpoint(state),max_bytes=max_bytes)
    # RUSAGE_SELF is monotonic process peak (Linux KiB).
    # Import resource after seal would require open, so use preimport below.
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    send({"stage":"result","logits":logits.tolist(),"state_sha_after":digest(end),"state_bytes_after":end["state_bytes"],"readout_ns":took_ns,"peak_rss_kib":rss,"reads":reads,"network_events":network,"query_received_wall_ns":time.time_ns()})

import resource
if __name__=="__main__":
    try: impl()
    except Exception as ex:
        send({"stage":"failure","error_type":type(ex).__name__,"error":str(ex),"phase":phase,"reads":reads,"network_events":network})
        sys.exit(1)
