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

import importlib.util,inspect,dataclasses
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
    global phase,project_allowed,project_root,runtime_roots
    boot_guard=boot_network_guard()
    boot=receive(9*1024*1024)
    if set(boot)!={"core_path","core_sha256","model_path","model_sha256","profile_sha256","scope","max_state_bytes","dependencies","query_width","classes","query_ticks","query_elapsed","idle_ticks","idle_elapsed","idle_freeze","max_active_bytes","contract","runtime_locks"}:
        raise ValueError("invalid bootstrap envelope")
    max_bytes=boot["max_state_bytes"]
    if type(max_bytes) is not int or not 1<=max_bytes<=4*1024*1024:
        raise ValueError("invalid state budget")
    if boot["contract"]!="h05-p01-deliberation.g35.v2":raise ValueError("unsupported experiment contract")
    if not 1<=boot["query_width"]<=65536 or not 2<=boot["classes"]<=65536 or any(type(boot[k]) is not int or not 0<=boot[k]<=64 for k in ("query_ticks","idle_ticks")):
        raise ValueError("invalid experiment configuration")
    if not 0<=boot["idle_elapsed"]<=64 or not 0<=boot["query_elapsed"]<=64: raise ValueError("invalid elapsed time")
    if type(boot["idle_freeze"]) is not bool:raise ValueError("invalid idle freeze control")
    if type(boot["max_active_bytes"]) is not int or not max_bytes<=boot["max_active_bytes"]<=8*1024*1024:raise ValueError("invalid numeric active capacity")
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
    runtime_locks=boot["runtime_locks"]
    if not isinstance(runtime_locks,dict) or len(runtime_locks)>4:raise ValueError("invalid approved runtime manifest")
    for root,records in runtime_locks.items():
        if not os.path.isabs(root) or os.path.realpath(root)!=root or not isinstance(records,dict) or not 1<=len(records)<=128:raise ValueError("invalid runtime root")
        for rel,expected in records.items():
            parts=rel.split("/")
            if len(parts)!=2 or not parts[0].endswith(".dist-info") or parts[1] not in ("RECORD","METADATA") or ".." in parts:raise ValueError("runtime metadata path")
            path=os.path.join(root,rel)
            if not os.path.realpath(path).startswith(root+os.sep):raise ValueError("outside runtime path")
            with open(path,"rb") as fd:
                if hashlib.file_digest(fd,"sha256").hexdigest()!=expected:raise ValueError("runtime dependency metadata changed")
        runtime_roots=(*runtime_roots,root)
        sys.path.insert(0,root)
    locked_profile=digest({"core":boot["core_sha256"],"contract":boot["contract"],"dependencies":{os.path.basename(p):sha for p,sha in dependencies.items()},"runtime_locks":list(runtime_locks.values())})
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
    accepts_idle_freeze="freeze" in inspect.signature(core.advance).parameters
    if boot["idle_freeze"] and not accepts_idle_freeze:raise ValueError("core does not implement frozen idle control")
    accepts_query_clock="elapsed_active_time" in inspect.signature(core.begin_query).parameters
    if boot["query_elapsed"] and not accepts_query_clock:raise ValueError("core does not accept query clock")
    def begin(state,query):
        return core.begin_query(state,query,elapsed_active_time=boot["query_elapsed"]) if accepts_query_clock else core.begin_query(state,query)
    if any(name in sys.modules for name in ("data","dataset","train","evaluator","baseline_data","p01_data")):
        raise RuntimeError("data generator/trainer imported into closed worker")
    # Warm only public zero input before sealing; actual history/state and query are absent.
    import contextlib
    torch=sys.modules.get("torch")
    if torch is not None: torch.set_num_threads(1)
    with torch.no_grad() if torch is not None else contextlib.nullcontext():
        dummy=core.initialize(seed=0)
        # No history or real query in bootstrap. Exercise only numeric dummy paths.
        dummy=core.advance(dummy,1,1) if boot["idle_ticks"] else dummy
        qdummy=begin(dummy,np.zeros(boot["query_width"],dtype=np.float32))
        qdummy=core.think(qdummy,1 if boot["query_ticks"] else 0)
        _=core.readout(qdummy)
    del dummy, qdummy, _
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
    def actual_arrays(x, *, is_query=False, step=None):
        # Supported research adapter states are explicit dicts/dataclasses only.
        # Cross-check exporter against actual live numeric fields, reject hidden leaves.
        fields=x if isinstance(x,dict) else vars(x) if dataclasses.is_dataclass(x) else None
        if not isinstance(fields,dict):raise TypeError("state must expose explicit numeric dict/dataclass")
        out={};control_bytes=0
        def numeric(v):
            if isinstance(v,np.ndarray):return v
            if torch is not None and isinstance(v,torch.Tensor):return v.detach().cpu().numpy()
            raise TypeError("unsupported live state field")
        for k,v in fields.items():
            if not isinstance(k,str):raise ValueError("nonstring state field")
            if is_query and k=="persistent":
                if not isinstance(v,dict):raise TypeError("persistent query field must be dict")
                for name,z in v.items():out["p_"+name]=numeric(z)
            elif is_query and k=="steps":
                if type(v) is not int or v!=step:raise ValueError("query step control mismatch")
                control_bytes+=8  # bounded logical integer, actual Python overhead measured via RSS
            else:out[k]=numeric(v)
        return out,control_bytes
    state=core.restore(arrays)
    exported=encode_arrays(core.checkpoint(state),max_bytes=max_bytes)
    if exported!=snapshot["payload"]["numeric"]: raise RuntimeError("restore did not faithfully roundtrip numeric checkpoint")
    live,_=actual_arrays(state)
    if encode_arrays(live,max_bytes=max_bytes)!=exported:raise RuntimeError("checkpoint omitted live persistent tensor")
    del live
    # Idle has no query. Fixed elapsed and idle work are independent from query computation.
    idle_before=digest(exported);restore_hash=snapshot["sha256"];restored_bytes=exported["state_bytes"]
    del sf,snapshot,arrays,exported
    phase="sealed_idle"
    t_idle=time.perf_counter_ns()
    with torch.no_grad() if torch is not None else contextlib.nullcontext():
        if boot["idle_ticks"] or boot["idle_elapsed"]:
            if accepts_idle_freeze:state=core.advance(state,boot["idle_elapsed"],boot["idle_ticks"],freeze=boot["idle_freeze"])
            else:state=core.advance(state,boot["idle_elapsed"],boot["idle_ticks"])
    persistent=encode_arrays(core.checkpoint(state),max_bytes=max_bytes)
    idle_after=digest(persistent); p_bytes=persistent["state_bytes"]
    live,_=actual_arrays(state)
    if encode_arrays(live,max_bytes=max_bytes)!=persistent:raise RuntimeError("idle state checkpoint omitted live tensor")
    del live
    p_shapes={k:{"shape":v["shape"],"dtype":v["dtype"]} for k,v in persistent["arrays"].items()}
    del persistent
    send({"stage":"state_ready","checkpoint_sha256":restore_hash,"state_bytes":restored_bytes,"watermark":watermark,"tick":tick,
          "idle_before_sha":idle_before,"idle_after_sha":idle_after,"idle_ticks":boot["idle_ticks"],"idle_elapsed":boot["idle_elapsed"],"idle_freeze":boot["idle_freeze"],
          "idle_ns":time.perf_counter_ns()-t_idle,"persistent_bytes_after_idle":p_bytes,"restored_wall_ns":time.time_ns()})
    phase="sealed_query"
    frame=receive(1024*1024)
    if set(frame)!={"numeric"}:raise ValueError("query frame may only carry numeric current question")
    q=decode_arrays(frame["numeric"],max_bytes=min(boot["query_width"]*8,4*65536))
    if set(q)!={"query"} or q["query"].shape!=(boot["query_width"],) or q["query"].dtype!=np.dtype("float32"):raise ValueError("query schema mismatch")
    current=q["query"];q_bytes=current.nbytes;del frame,q
    capacities=[]; tick_hashes=[]
    def verify_persistent():
        arr=encode_arrays(core.checkpoint(state),max_bytes=max_bytes)
        if digest(arr)!=idle_after:raise RuntimeError("query mutated protected persistent history")
    def measure_query(x,step):
        exported=encode_arrays(core.export_query_state(x),max_bytes=boot["max_active_bytes"])
        actual,control_bytes=actual_arrays(x,is_query=True,step=step)
        if encode_arrays(actual,max_bytes=boot["max_active_bytes"])!=exported:raise RuntimeError("query exporter omitted or changed live tensor")
        fields=exported["arrays"]
        pq={k[2:]:{"shape":v["shape"],"dtype":v["dtype"]} for k,v in fields.items() if k.startswith("p_")}
        if pq!=p_shapes:raise ValueError("query export must account for every declared persistent tensor")
        # Conservative active budget includes original and exported persistent
        # state even if they alias, as well as the standalone query.
        qtotal=exported["state_bytes"]
        embedded_p=sum(np.dtype(fields['p_'+k]['dtype']).itemsize*int(np.prod(fields['p_'+k]['shape'],dtype=np.int64)) for k in pq)
        upper=int(p_bytes+q_bytes+qtotal+control_bytes)
        if upper>boot["max_active_bytes"]:raise ValueError("persistent+scratch upper bound exceeds cap")
        capacities.append({"step":step,"persistent_bytes":p_bytes,"query_state_bytes":qtotal,
                           "embedded_persistent_bytes":int(embedded_p),"query_scratch_bytes":int(qtotal-embedded_p),
                           "standalone_query_bytes":q_bytes,"query_step_control_bytes":control_bytes,"active_conservative_upper_bytes":upper,
                           "field_schema":{k:{"shape":v["shape"],"dtype":v["dtype"]} for k,v in fields.items()}})
        tick_hashes.append(digest(exported)); verify_persistent()
    t0=time.perf_counter_ns(); model_compute_ns=0
    with torch.no_grad() if torch is not None else contextlib.nullcontext():
        tb=time.perf_counter_ns();work=begin(state,current);model_compute_ns+=time.perf_counter_ns()-tb
        measure_query(work,0)
        for step in range(boot["query_ticks"]):
            tb=time.perf_counter_ns();work=core.think(work,1);model_compute_ns+=time.perf_counter_ns()-tb
            measure_query(work,step+1)
        tb=time.perf_counter_ns();logits=np.asarray(core.readout(work),dtype=np.float32).reshape(-1);model_compute_ns+=time.perf_counter_ns()-tb
    took_ns=time.perf_counter_ns()-t0
    if logits.shape!=(boot["classes"],) or not np.all(np.isfinite(logits)):raise ValueError("invalid model readout")
    measure_query(work,boot["query_ticks"]);after_read=capacities.pop();tick_hashes.pop()
    active_upper=max([x["active_conservative_upper_bytes"] for x in capacities]+[after_read["active_conservative_upper_bytes"]+logits.nbytes])
    if active_upper>boot["max_active_bytes"]:raise ValueError("query active byte budget exceeded after logits")
    # Query work is not exported back to a persistent checkpoint.
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    send({"stage":"result","logits":logits.tolist(),"persistent_sha_before_query":idle_after,"persistent_unchanged":True,
          "capacities":capacities,"query_state_hashes":tick_hashes,"active_upper_bytes":active_upper,"query_ticks_requested":boot["query_ticks"],"query_elapsed_fixed":boot["query_elapsed"],
          "think_calls":boot["query_ticks"],"query_hash_changed_ticks":sum(a!=b for a,b in zip(tick_hashes,tick_hashes[1:])),
          "readout_ns":took_ns,"model_compute_ns":model_compute_ns,"peak_rss_kib":rss,"reads":reads,"network_events":network,"query_received_wall_ns":time.time_ns()})

import resource
if __name__=="__main__":
    try: impl()
    except Exception as ex:
        send({"stage":"failure","error_type":type(ex).__name__,"error":str(ex),"phase":phase,"reads":reads,"network_events":network})
        sys.exit(1)
