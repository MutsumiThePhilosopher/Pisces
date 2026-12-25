"""H05 P0 host-side research interface. No official Pisces integration.
Modes: H-mixed permits explicitly supplied authorized event features in the host
process; no network/model APIs are implemented. N-closed receives one numeric
state and fixed model in a fresh child and installs a restrictive syscall wall.
"""
from __future__ import annotations
import hashlib, importlib.util, json, os, select, shutil, subprocess, sys, tempfile, time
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

class ResearchSession:
    """Lifecycle of numeric research state; no journal writes, scheduler or API."""
    def __init__(self, *, core_path, model_path, mode, scope="synthetic_world", seed=1,
                 max_state_bytes=DEFAULT_MAX_BYTES,query_width=41,classes=4):
        if mode not in MODES: raise ValueError("unknown evidence mode")
        self.mode=mode; self.scope=scope; self.seed=seed; self.max_state_bytes=max_state_bytes
        self.query_width=query_width;self.classes=classes
        self.core_path=str(Path(core_path).resolve(strict=True)); self.model_path=str(Path(model_path).resolve(strict=True))
        self.core_sha256=filehash(self.core_path); self.model_sha256=filehash(self.model_path)
        self.core=import_core(self.core_path).load_core(self.model_path)
        self.state=None; self.watermark=0;self.tick=0;self.frozen=False
        self.telemetry=[];self.channel=None
        sibling=Path(self.core_path).with_name("schema.py")
        self.dependencies={str(sibling):filehash(sibling)} if sibling.is_file() else {}
        self.profile_sha256=digest({"core":self.core_sha256,"dependencies":{Path(p).name:sha for p,sha in self.dependencies.items()}})

    def initialize(self):
        if self.frozen: raise RuntimeError("encoding phase closed")
        self.state=self.core.initialize(seed=self.seed);self.watermark=0;self.tick=0
        self._check();return self

    def _editable(self):
        if self.frozen: raise RuntimeError("encoding phase closed; no new event or feedback")
        if self.state is None: raise RuntimeError("initialize first")

    def _check(self):
        self.checkpoint()

    def observe(self,event_features):
        self._editable(); x=np.asarray(event_features,dtype=np.float32)
        if x.shape!=(self.query_width,) or not np.all(np.isfinite(x)): raise ValueError("invalid event tensor")
        self.state=self.core.observe(self.state,x);self.watermark+=1;self._check();return self

    def advance(self,elapsed_active_time,tick_budget):
        self._editable()
        if not 0<=elapsed_active_time<=64 or type(tick_budget) is not int or not 0<=tick_budget<=64: raise ValueError("invalid tick budget")
        self.state=self.core.advance(self.state,elapsed_active_time,tick_budget);self.tick+=tick_budget;self._check();return self

    def feedback(self,verified_outcome_features):
        self._editable(); x=np.asarray(verified_outcome_features,dtype=np.float32)
        if x.shape!=(self.query_width,) or not np.all(np.isfinite(x)): raise ValueError("invalid outcome tensor")
        self.state=self.core.feedback(self.state,x);self._check();return self

    def checkpoint(self):
        if self.state is None: raise RuntimeError("initialize first")
        return pack(self.core.checkpoint(self.state),model_sha256=self.model_sha256,profile_sha256=self.profile_sha256,scope=self.scope,
                    watermark=self.watermark,tick=self.tick,max_bytes=self.max_state_bytes)

    def restore_verified(self,snapshot):
        self._editable()
        arr,w,t=unpack(snapshot,model_sha256=self.model_sha256,profile_sha256=self.profile_sha256,scope=self.scope,max_bytes=self.max_state_bytes)
        state=self.core.restore(arr)
        if encode_arrays(self.core.checkpoint(state),self.max_state_bytes)!=snapshot["payload"]["numeric"]:
            raise RuntimeError("numeric restore mismatch")
        self.state=state;self.watermark=w;self.tick=t;return self

    def readout(self,query):
        if self.mode!="H-mixed": raise RuntimeError("N-closed requires closed_readout() and query callback")
        self._editable()
        q=np.asarray(query,dtype=np.float32)
        if q.shape!=(self.query_width,) or not np.all(np.isfinite(q)): raise ValueError("invalid query")
        logits=np.asarray(self.core.readout(self.state,q),dtype=np.float32).reshape(-1)
        if logits.shape!=(self.classes,) or not np.all(np.isfinite(logits)): raise ValueError("invalid readout")
        return logits

    def prepare_closed(self,*,ticks=0,elapsed=0,timeout=60):
        """Seal a fresh worker BEFORE generating any historical/evaluator world."""
        if self.mode!="N-closed" or self.channel is not None: raise RuntimeError("invalid closed preparation")
        self.channel=ClosedChannel(core_path=self.core_path,model_path=self.model_path,core_sha256=self.core_sha256,
            model_sha256=self.model_sha256,profile_sha256=self.profile_sha256,scope=self.scope,max_state_bytes=self.max_state_bytes,query_width=self.query_width,
            classes=self.classes,ticks=ticks,elapsed=elapsed,dependencies=self.dependencies,timeout=timeout)
        return self.channel.sealed

    def closed_readout(self,make_query:Callable[[],np.ndarray],*,ticks=0,elapsed=0,timeout=60):
        """Parent evaluator retains truth; query callback invoked after seal ack."""
        if self.mode!="N-closed": raise RuntimeError("strict evidence needs N-closed mode")
        self._editable()
        snapshot=self.checkpoint();self.frozen=True
        if self.channel is None:
            self.prepare_closed(ticks=ticks,elapsed=elapsed,timeout=timeout)
        elif self.channel.boot["ticks"]!=ticks or self.channel.boot["elapsed"]!=elapsed:
            self.channel.close();raise ValueError("closed plan must be frozen before history generation")
        try:return self.channel.run(snapshot,make_query)
        finally:self.channel.close();self.channel=None

class ClosedChannel:
    def __init__(self,*,core_path,model_path,core_sha256,model_sha256,profile_sha256,scope,max_state_bytes,
                 query_width,classes,ticks,elapsed,dependencies=None,timeout=60):
        self.timeout=timeout;self.started=time.monotonic_ns();self.transcript=[]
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
            cp=copy_verified(core_path,core_sha256,"core.py")
            mp=copy_verified(model_path,model_sha256,"model.npz")
            dep_manifest={}
            for path,sha in (dependencies or {}).items():
                name=Path(path).name
                if name in ("core.py","model.npz","data.py","train.py","evaluator.py"): raise ValueError("unapproved dependency")
                dp=copy_verified(path,sha,name);dep_manifest[dp]=sha
            self.boot=dict(core_path=cp,model_path=mp,core_sha256=core_sha256,model_sha256=model_sha256,profile_sha256=profile_sha256,
                     scope=scope,max_state_bytes=max_state_bytes,query_width=query_width,classes=classes,
                     ticks=ticks,elapsed=elapsed,dependencies=dep_manifest)
            env={"PATH":os.defpath,"LANG":"C.UTF-8","LC_ALL":"C.UTF-8","HOME":"/nonexistent",
                 "OMP_NUM_THREADS":"1","MKL_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","NUMEXPR_NUM_THREADS":"1",
                 "CUDA_VISIBLE_DEVICES":"","PYTHONDONTWRITEBYTECODE":"1","PYTHONNOUSERSITE":"1"}
            script=str(Path(__file__).with_name("closed_worker.py").resolve())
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

    def run(self,snapshot,make_query:Callable[[],np.ndarray]):
        boot=self.boot
        unpack(snapshot,model_sha256=boot["model_sha256"],profile_sha256=boot["profile_sha256"],scope=boot["scope"],max_bytes=boot["max_state_bytes"])
        encoded_at=time.time_ns();self._send({"snapshot":snapshot});self.transcript.append("state")
        restored=self._receive();self.transcript.append("state_ready")
        if restored.get("stage")!="state_ready" or restored["checkpoint_sha256"]!=snapshot["sha256"]: raise RuntimeError("snapshot restore acknowledgement failed")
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
                "dependencies":{Path(p).name:sha for p,sha in boot["dependencies"].items()},"profile_sha256":boot["profile_sha256"],
                "sealed":{**self.sealed,**{k:v for k,v in restored.items() if k!="stage"}},"result":result,"stderr":stderr,
                "wall_ns":time.monotonic_ns()-self.started,"peak_rss_kib":result["peak_rss_kib"]}

    def close(self):
        proc=self.proc
        if proc is not None:
            if proc.poll() is None:proc.kill();proc.wait()
            if proc.stdin and not proc.stdin.closed:proc.stdin.close()
            proc.stdout.close();proc.stderr.close()
            self.proc=None
        self.temp.cleanup()


def closed_from_snapshot(snapshot,*,core_path,model_path,core_sha256,model_sha256,profile_sha256,scope,max_state_bytes,
                         query_width,classes,ticks,elapsed,make_query,timeout=60,dependencies=None):
    channel=ClosedChannel(core_path=core_path,model_path=model_path,core_sha256=core_sha256,
        model_sha256=model_sha256,profile_sha256=profile_sha256,scope=scope,max_state_bytes=max_state_bytes,query_width=query_width,
        classes=classes,ticks=ticks,elapsed=elapsed,dependencies=dependencies,timeout=timeout)
    try:return channel.run(snapshot,make_query)
    finally:channel.close()
