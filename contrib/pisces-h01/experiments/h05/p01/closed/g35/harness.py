"""H05 P0 host-side research interface. No official Pisces integration.
Modes: H-mixed permits explicitly supplied authorized event features in the host
process; no network/model APIs are implemented. N-closed receives one numeric
state and fixed model in a fresh child and installs a restrictive syscall wall.
"""
from __future__ import annotations
import hashlib, importlib.util, inspect, json, os, select, shutil, subprocess, sys, tempfile, time
from pathlib import Path
from typing import Callable
import numpy as np
from codec import pack, unpack, encode_arrays, canonical, digest, DEFAULT_MAX_BYTES

MODES=("H-mixed","N-closed")

def filehash(path):
    with open(path,"rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def import_core(path):
    path=str(Path(path).resolve(strict=True)); codehash=filehash(path)
    name="h05_core_"+codehash[:16]
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[name]=mod
    sys.path.insert(0,str(Path(path).parent))
    spec.loader.exec_module(mod)
    return mod

CONTRACT="h05-p01-deliberation.g35.v1"

def begin_query(core,state,q,elapsed=0):
    if "elapsed_active_time" in inspect.signature(core.begin_query).parameters:return core.begin_query(state,q,elapsed_active_time=elapsed)
    if elapsed:raise ValueError("core does not accept query clock")
    return core.begin_query(state,q)

def inference_context():
    import contextlib
    torch=sys.modules.get("torch")
    return torch.no_grad() if torch is not None else contextlib.nullcontext()

class ResearchSession:
    """Numerical research state with explicit sequence watermarks; no runtime integration."""
    def __init__(self, *, core_path, model_path, mode, scope="synthetic_world", seed=1,
                 max_state_bytes=4096,max_active_bytes=65536,event_width=62,query_width=44,classes=9,dependencies=None,runtime_paths=None):
        if mode not in MODES:raise ValueError("unknown evidence mode")
        if not 1<=max_state_bytes<=max_active_bytes<=8*1024*1024:raise ValueError("capacity limits")
        self.mode=mode;self.scope=scope;self.seed=seed;self.max_state_bytes=max_state_bytes;self.max_active_bytes=max_active_bytes
        self.event_width=event_width;self.query_width=query_width;self.classes=classes
        self.core_path=str(Path(core_path).resolve(strict=True));self.model_path=str(Path(model_path).resolve(strict=True))
        self.core_sha256=filehash(self.core_path);self.model_sha256=filehash(self.model_path)
        self.state=None;self.watermark=0;self.tick=0;self.frozen=False;self.channel=None
        sibling=Path(self.core_path).with_name("schema.py")
        paths=[sibling] if sibling.is_file() else []
        paths += [Path(p).resolve(strict=True) for p in (dependencies or ())]
        self.dependencies={str(p):filehash(p) for p in paths}
        self.runtime_locks={}
        for requested in sorted(runtime_paths or (),key=str):
            root=Path(requested).resolve(strict=True)
            if not root.is_dir():raise ValueError("approved runtime root must be directory")
            records={str(p.relative_to(root)):filehash(p) for p in sorted(root.glob("*.dist-info/RECORD"))}
            records.update({str(p.relative_to(root)):filehash(p) for p in sorted(root.glob("*.dist-info/METADATA"))})
            if not records or not any(n.endswith("/RECORD") for n in records):raise ValueError("runtime path must be installed package root")
            self.runtime_locks[str(root)]=records
            sys.path.insert(0,str(root))
        for p in paths:sys.path.insert(0,str(p.parent))
        self.core=import_core(self.core_path).load_core(self.model_path)
        self.profile_sha256=digest({"core":self.core_sha256,"contract":CONTRACT,"dependencies":{Path(p).name:sha for p,sha in self.dependencies.items()},"runtime_locks":list(self.runtime_locks.values())})
    
    def initialize(self):
        if self.frozen or self.state is not None:raise RuntimeError("one initialization per session")
        with inference_context():self.state=self.core.initialize(seed=self.seed)
        self.watermark=0;self.tick=0;self.checkpoint();return self
    
    def _editable(self):
        if self.frozen:raise RuntimeError("encoding phase closed")
        if self.state is None:raise RuntimeError("initialize first")
    
    def _require_prepared(self):
        self._editable()
        if self.mode=="N-closed" and self.channel is None:raise RuntimeError("prepare_closed before history encoding")
    
    def _new_numeric(self,new):
        return encode_arrays(self.core.checkpoint(new),max_bytes=self.max_state_bytes)
    
    def _step(self,features,event_seq,method):
        self._require_prepared()
        if type(event_seq) is not int or event_seq!=self.watermark+1:raise ValueError("duplicate, missing, or out-of-order event")
        x=np.asarray(features,dtype=np.float32)
        if x.shape!=(self.event_width,) or not np.all(np.isfinite(x)):raise ValueError("invalid event tensor")
        # Compute on independent numeric copy so an invalid update cannot mutate the committed state.
        old=self.core.checkpoint(self.state)
        with inference_context():new=getattr(self.core,method)(self.core.restore(old),x)
        self._new_numeric(new)
        self.state=new;self.watermark=event_seq;return self
    
    def observe(self,event_features,*,event_seq):return self._step(event_features,event_seq,"observe")
    def feedback(self,verified_outcome_features,*,event_seq):return self._step(verified_outcome_features,event_seq,"feedback")
    
    def advance(self,elapsed_active_time,tick_budget):
        self._require_prepared()
        if not 0<=elapsed_active_time<=64 or type(tick_budget) is not int or not 0<=tick_budget<=64:raise ValueError("invalid idle budget")
        with inference_context():new=self.core.advance(self.core.restore(self.core.checkpoint(self.state)),elapsed_active_time,tick_budget)
        self._new_numeric(new);self.state=new;self.tick+=tick_budget;return self
    
    def checkpoint(self):
        if self.state is None:raise RuntimeError("initialize first")
        return pack(self.core.checkpoint(self.state),model_sha256=self.model_sha256,profile_sha256=self.profile_sha256,scope=self.scope,
                    watermark=self.watermark,tick=self.tick,max_bytes=self.max_state_bytes)
    
    def restore_verified(self,snapshot,*,expected_watermark=None):
        self._require_prepared()
        arr,w,t=unpack(snapshot,model_sha256=self.model_sha256,profile_sha256=self.profile_sha256,scope=self.scope,max_bytes=self.max_state_bytes)
        if w<self.watermark or t<self.tick or (expected_watermark is not None and w!=expected_watermark):raise ValueError("checkpoint stale or watermark mismatch")
        state=self.core.restore(arr)
        if self._new_numeric(state)!=snapshot["payload"]["numeric"]:raise RuntimeError("numeric restore mismatch")
        self.state=state;self.watermark=w;self.tick=t;return self
    
    def readout(self,query,*,query_ticks=0,query_elapsed=0):
        if self.mode!="H-mixed":raise RuntimeError("N-closed requires closed_readout() and query callback")
        self._editable()
        q=np.asarray(query,dtype=np.float32)
        if q.shape!=(self.query_width,) or not np.all(np.isfinite(q)):raise ValueError("invalid query")
        if type(query_ticks) is not int or not 0<=query_ticks<=64:raise ValueError("invalid query ticks")
        original=self.core.checkpoint(self.state)
        with inference_context():
            work=begin_query(self.core,self.core.restore(original),q,query_elapsed)
            for _ in range(query_ticks):work=self.core.think(work,1)
            logits=np.asarray(self.core.readout(work),dtype=np.float32).reshape(-1)
        if logits.shape!=(self.classes,) or not np.all(np.isfinite(logits)):raise ValueError("invalid readout")
        return logits
    
    def prepare_closed(self,*,query_ticks=0,query_elapsed=0,idle_ticks=0,idle_elapsed=0,idle_freeze=False,timeout=60):
        """Seal a fresh worker BEFORE generating or encoding an evaluator world."""
        self._editable()
        if self.mode!="N-closed" or self.channel is not None or self.watermark or self.tick:raise RuntimeError("invalid closed preparation")
        self.channel=ClosedChannel(core_path=self.core_path,model_path=self.model_path,core_sha256=self.core_sha256,
            model_sha256=self.model_sha256,profile_sha256=self.profile_sha256,scope=self.scope,max_state_bytes=self.max_state_bytes,
            max_active_bytes=self.max_active_bytes,query_width=self.query_width,classes=self.classes,
            query_ticks=query_ticks,query_elapsed=query_elapsed,idle_ticks=idle_ticks,idle_elapsed=idle_elapsed,idle_freeze=idle_freeze,dependencies=self.dependencies,runtime_locks=self.runtime_locks,timeout=timeout)
        return self.channel.sealed
    
    def stage_closed_state(self):
        """Stage and verify while question is still unknown. Supports paired workers."""
        if self.mode!="N-closed":raise RuntimeError("strict evidence needs N-closed mode")
        self._require_prepared()
        snap=self.checkpoint();self.frozen=True
        try:return self.channel.stage_snapshot(snap)
        except BaseException:self.close();raise

    def finish_closed_readout(self,make_query):
        if not self.frozen or self.channel is None:raise RuntimeError("stage_closed_state before query")
        try:return self.channel.finish_query(make_query)
        finally:self.close()

    def closed_readout(self,make_query:Callable[[],np.ndarray]):
        self.stage_closed_state()
        return self.finish_closed_readout(make_query)
    
    def close(self):
        if self.channel is not None:self.channel.close();self.channel=None

class ClosedChannel:
    def __init__(self,*,core_path,model_path,core_sha256,model_sha256,profile_sha256,scope,max_state_bytes,
                 max_active_bytes,query_width,classes,query_ticks,query_elapsed,idle_ticks,idle_elapsed,idle_freeze,dependencies=None,runtime_locks=None,timeout=60):
        self.timeout=timeout;self.started=time.monotonic_ns();self.transcript=[];self.staged=None;self.finished=False
        self.temp=tempfile.TemporaryDirectory(prefix="h05-fixed-cwd-")
        self.proc=None
        try:
            # Staging consists exclusively of pinned slow weights and trusted source.
            # No original corpus path/ID, no data.py, no evaluator, no train script.
            cwd=Path(self.temp.name); source_dir=cwd/'fixed';source_dir.mkdir()
            def copy_verified(p,sha,name):
                dest=source_dir/name;shutil.copyfile(p,dest)
                if filehash(dest)!=sha: raise RuntimeError("fixed artifact changed: "+name)
                return str(dest)
            main_name=Path(core_path).name
            if not main_name.endswith(".py") or main_name in ("data.py","p01_data.py","train.py","evaluator.py"):raise ValueError("unapproved core filename")
            cp=copy_verified(core_path,core_sha256,main_name)
            mp=copy_verified(model_path,model_sha256,"model.npz")
            dep_manifest={}
            for path,sha in (dependencies or {}).items():
                name=Path(path).name
                if name in (main_name,"model.npz","data.py","p01_data.py","train.py","evaluator.py"): raise ValueError("unapproved dependency")
                if name in {Path(p).name for p in dep_manifest}:raise ValueError("duplicate dependency basename")
                dp=copy_verified(path,sha,name);dep_manifest[dp]=sha
            self.boot=dict(core_path=cp,model_path=mp,core_sha256=core_sha256,model_sha256=model_sha256,profile_sha256=profile_sha256,
                     scope=scope,max_state_bytes=max_state_bytes,max_active_bytes=max_active_bytes,query_width=query_width,classes=classes,
                     contract=CONTRACT,query_ticks=query_ticks,query_elapsed=query_elapsed,idle_ticks=idle_ticks,idle_elapsed=idle_elapsed,idle_freeze=idle_freeze,dependencies=dep_manifest,runtime_locks=runtime_locks or {})
            env={"PATH":os.defpath,"LANG":"C.UTF-8","LC_ALL":"C.UTF-8","HOME":"/nonexistent",
                 "OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1",
                 "CUDA_VISIBLE_DEVICES":"","PYTHONDONTWRITEBYTECODE":"1","PYTHONNOUSERSITE":"1"}
            script=str(Path(__file__).with_name("worker.py").resolve())
            empty=cwd/'empty';empty.mkdir()
            self.proc=subprocess.Popen([sys.executable,"-I","-B",script],cwd=empty,env=env,stdin=subprocess.PIPE,
                                 stdout=subprocess.PIPE,stderr=subprocess.PIPE,close_fds=True)
            self._send(self.boot);self.transcript.append("boot")
            self.sealed=self._receive();self.transcript.append("sealed")
            if self.sealed.get("stage")!="sealed": raise RuntimeError("seal acknowledgement failed")
        except BaseException:self.close();raise

    def _send(self,x):
        self.proc.stdin.write(canonical(x)+b"\n");self.proc.stdin.flush()

    def _receive(self):
        if not select.select([self.proc.stdout],[],[],self.timeout)[0]: raise TimeoutError("sealed process timeout")
        line=self.proc.stdout.readline(5*1024*1024)
        if not line or not line.endswith(b"\n"): raise RuntimeError("closed worker disconnected")
        result=json.loads(line)
        if result.get("stage")=="failure": raise RuntimeError(f"closed worker failed: {result['phase']} {result['error_type']}: {result['error']}")
        return result

    def stage_snapshot(self,snapshot):
        if self.staged is not None or self.finished:raise RuntimeError("duplicate snapshot staging")
        boot=self.boot
        _,watermark,tick=unpack(snapshot,model_sha256=boot["model_sha256"],profile_sha256=boot["profile_sha256"],scope=boot["scope"],max_bytes=boot["max_state_bytes"])
        encoded_at=time.time_ns();self._send({"snapshot":snapshot});self.transcript.append("state")
        restored=self._receive();self.transcript.append("state_ready")
        if restored.get("stage")!="state_ready" or restored["checkpoint_sha256"]!=snapshot["sha256"] or restored["watermark"]!=watermark or restored["tick"]!=tick: raise RuntimeError("snapshot restore acknowledgement failed")
        self.staged=(encoded_at,restored)
        return restored

    def finish_query(self,make_query:Callable[[],np.ndarray]):
        if self.staged is None or self.finished:raise RuntimeError("single staged query required")
        self.finished=True
        boot=self.boot;encoded_at,restored=self.staged
        # Question callback runs ONLY after actual sealed restore has been acknowledged.
        query_start_ns=time.time_ns();q=np.asarray(make_query(),dtype=np.float32);generated_ns=time.time_ns()
        if q.shape!=(boot["query_width"],) or not np.all(np.isfinite(q)): raise ValueError("query schema mismatch")
        self._send({"numeric":encode_arrays({"query":q},max_bytes=boot["query_width"]*8)})
        self.transcript.append("query");self.proc.stdin.close()
        result=self._receive();self.transcript.append("result")
        rc=self.proc.wait(timeout=self.timeout)
        if rc!=0 or result.get("stage")!="result": raise RuntimeError(f"closed worker exited {rc}")
        stderr=self.proc.stderr.read(8192).decode("utf-8","replace")
        return {"mode":"N-closed","checkpoint_sent_wall_ns":encoded_at,"query_started_wall_ns":query_start_ns,"query_generated_wall_ns":generated_ns,
                "query_after_seal":query_start_ns>=restored["restored_wall_ns"]>=self.sealed["sealed_wall_ns"],
                "protocol":self.transcript.copy(),"core_sha256":boot["core_sha256"],"model_sha256":boot["model_sha256"],
                "dependencies":{Path(p).name:sha for p,sha in boot["dependencies"].items()},"profile_sha256":boot["profile_sha256"],"runtime_locks":boot["runtime_locks"],
                "sealed":{**self.sealed,**{k:v for k,v in restored.items() if k!="stage"}},"result":result,"stderr":stderr,
                "wall_ns":time.monotonic_ns()-self.started,"peak_rss_kib":result["peak_rss_kib"]}

    def run(self,snapshot,make_query):
        self.stage_snapshot(snapshot)
        return self.finish_query(make_query)

    def close(self):
        proc=self.proc
        if proc is not None:
            if proc.poll() is None:proc.kill();proc.wait()
            if proc.stdin and not proc.stdin.closed:proc.stdin.close()
            proc.stdout.close();proc.stderr.close()
            self.proc=None
        self.temp.cleanup()

